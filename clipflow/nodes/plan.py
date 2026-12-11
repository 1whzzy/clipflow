"""Nodes 9–12: the shared plan stage (words → Plan → checked → confirmed)."""
import re
import threading

from langgraph.runtime import Runtime

from ..agents import AgentFailed, AgentResult, AssetAgent, ComplianceAgent, SellingAgent, StoryboardAgent
from ..agents.assets import AssetInput, Candidate, to_clips
from ..agents.captions import Proofread
from ..agents.compliance import ComplianceInput, ReviewShot, VettedQuotes, reuse, verdict
from ..agents.selling import Case, ContentItem, SellingInput
from ..agents.storyboard import StoryboardInput, StoryItem, to_plan
from ..agents.script import _norm
from ..contracts import (
    ClipRef, Decision, Finding, FrameTags, Plan, QuoteList, Review, ScriptLines, Shot, Speech, Transcript, Word,
)
from ..graph.context import RunContext
from ..graph.routing import already_tried
from ..graph.state import RunState
from ..storage.artifacts import content_hash
from ..rules import MUST_FIX, caption_edit_problems, plan_rule_findings
from ._human import ask, blocking_issues, waivable_findings
from ._util import load, request, rework_notes, trace, warning_flags

CHARS_PER_MINUTE = 235  # script length → duration estimate where no voice can be made (V2.0 §5.1 said 220; the
# voice-over with its pauses ran at 236 on 2026-12-03)


def _items(ctx: RunContext, state: RunState, quotes: list | None = None) -> list[StoryItem]:
    """The storyboard's lines. `quotes`: these instead of the ones in the state (select_quotes asks
    ahead of time, before it has stored them)."""
    if state["mode"] == "slice":
        clauses = {c.i: c for c in load(ctx, state, "clauses", Transcript).lines}
        tags = load(ctx, state, "frame_tags", FrameTags).tags if state.get("frame_tags") else []
        items = []
        for q in quotes if quotes is not None else load(ctx, state, "quotes", QuoteList).quotes:
            start, end = cut_points(clauses, q.line_ids, ctx.rules, getattr(ctx.asr, "quietest", None), q.asset_id)
            seen = [t for t in tags if start <= t.at_ms <= end]
            items.append(StoryItem(seq=q.seq, text=q.text, duration_ms=end - start, point=q.point,
                                   source_asset_id=q.asset_id, source_line_ids=q.line_ids,
                                   live_shot_type=seen[0].shot_type if seen else None))
        return items
    lines = load(ctx, state, "script_lines", ScriptLines).lines
    return [StoryItem(seq=ln.seq, text=ln.text, point=ln.point, duration_ms=ms)
            for ln, ms in zip(lines, voice_lengths(ctx, state, lines), strict=True)]


def voice_lengths(ctx: RunContext, state: RunState, lines: list) -> list[int]:
    """How long each line of the voice-over lasts. The voice is made now (each line is kept, so the tts step only
    picks it up): footage chosen for an estimate ran short or long once the real voice came (2026-12-03 review).
    No voice to be had: the estimate."""
    req = request(ctx, state)
    try:
        clips = ctx.tts.speak(req.run_id, lines, req.options.voice)
        if len(clips) == len(lines):
            return [max(1000, c.out_ms - c.in_ms) for c in clips]
    except Exception:  # noqa: BLE001  no TTS service here: estimate
        pass
    return [max(1000, len(_norm(ln.text)) * 60_000 // CHARS_PER_MINUTE) for ln in lines]


def storyboard(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """9. 卖点匹配 Agent, then 分镜生成 Agent → a new Plan version (whole, never merged with the old one)."""
    ctx = runtime.context
    req = request(ctx, state)
    items = _items(ctx, state)
    selling = SellingAgent().run_cached(selling_input(ctx, req, [(i.seq, i.text) for i in items]), ctx.models,
                                        ctx.store)

    b_inp = board_input(ctx, state, req, items, selling.output)
    fixed = load(ctx, state, "proofread", Proofread) if state.get("proofread") else None
    entries = []
    if req.mode == "material":  # where a viewer would pause in each line: the captions and pictures change there
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as pool:  # at the same time as the storyboard
            breaks = pool.submit(caption_breaks, ctx, req, items)
            board = StoryboardAgent().run_cached(b_inp, ctx.models, ctx.store)
            fixed, entries = breaks.result()
    else:
        board = StoryboardAgent().run_cached(b_inp, ctx.models, ctx.store)
    plan = to_plan(b_inp, board.output)
    if fixed:  # captions with the recognizer's mistakes fixed, and where to break them (字幕校对)
        shots = []
        for s in plan.shots:
            caption = fixed.captions.get(s.line, s.caption)
            shots.append(s.model_copy(update={"caption": caption, "caption_cues": fixed.cues.get(caption, [])}))
        plan = plan.model_copy(update={"shots": shots})
    if state.get("quotes"):
        picked = load(ctx, state, "quotes", QuoteList)
        plan = plan.model_copy(update={"title": picked.title, "title_accent": picked.title_accent,
                                       "title_look": picked.title_look, "polished": picked.polished or not ctx.rules.finish})
    return {"selling": ctx.store.put("selling", selling.output),
            "plan": ctx.store.put("plan", plan), "plan_by": "agent",
            "trace": [trace("storyboard", selling), trace("storyboard", board), *entries],
            "flags": warning_flags("selling", selling) + warning_flags("storyboard", board)}


def caption_breaks(ctx: RunContext, req, items: list[StoryItem]) -> tuple[Proofread | None, list]:
    """Material mode: 字幕校对 on the script's lines, for where to break each into caption pieces (an even split cut
    「小 / 熊」, 2026-12-03). The words are the script's own: a piece that changes one is dropped by the agent."""
    from ..agents.captions import CaptionAgent, CaptionInput, CaptionLine, proofread

    inp = CaptionInput(product=req.product, lines=[CaptionLine(seq=i.seq, text=i.text) for i in items],
                       known_fixes={}, max_chars=ctx.rules.caption_cue_chars)
    try:
        result = CaptionAgent().run_cached(inp, ctx.models, ctx.store)
    except Exception:  # noqa: BLE001  no breaks: split at punctuation, as before
        return None, []
    fixed = proofread(inp, result.output)
    return Proofread(captions={}, cues=fixed.cues), [trace("storyboard", result)]


def _proofread(ctx: RunContext, state: RunState) -> dict[str, str]:
    """{spoken line: corrected caption} from select_quotes, or empty."""
    return load(ctx, state, "proofread", Proofread).captions if state.get("proofread") else {}


def board_input(ctx: RunContext, state: RunState, req, items: list[StoryItem], selling) -> StoryboardInput:
    """分镜生成's question. One function, so select_quotes can ask it ahead of time (see prefetch_plan)."""
    previous = load(ctx, state, "plan", Plan).version if state.get("plan") else 0
    return StoryboardInput(run_id=req.run_id, mode=req.mode, product=req.product.name, category=req.product.category,
                           items=items, selling=selling, target_ms=req.options.target_ms,
                           max_same_in_a_row=ctx.rules.max_same_shot_type_in_a_row, plan_version=previous + 1,
                           footage_types=footage_types(ctx, req) if req.mode == "material" else [],
                           rework_notes=rework_notes(ctx, state))


def footage_types(ctx: RunContext, req) -> list[str]:
    """The kinds of picture the library has of this product: material mode can show nothing else, so the storyboard
    picks among them (it asked for kinds that weren't there, and code swapped them silently)."""
    try:
        found = ctx.library.find(req.product.name, req.product.colors, None, 0)
    except Exception:  # noqa: BLE001  no library here: any kind
        return []
    return sorted({r.shot_type for _, r in found if r.shot_type})


def prefetch_plan(ctx: RunContext, state: RunState, req, quotes: list) -> list:
    """卖点匹配 and then 分镜生成 for these lines, into the agent cache, while select_quotes checks
    them for compliance (7-13 s; the two together take 15-20 s). When the lines pass, storyboard
    asks the same questions and gets both answers at once. Returns the agent results that were made
    (for the trace: storyboard itself then only sees cache hits). Best effort: storyboard handles failures."""
    done = []
    try:
        if getattr(ctx.asr, "check_edges", None) and state["mode"] == "slice" and ctx.rules.finish:
            _listen_ahead(ctx, state, quotes)
            _look_ahead(ctx, state, quotes)
        items = _items(ctx, state, quotes)
        selling = SellingAgent().run_cached(selling_input(ctx, req, [(i.seq, i.text) for i in items]), ctx.models,
                                            ctx.store)
        done.append(selling)
        done.append(StoryboardAgent().run_cached(board_input(ctx, state, req, items, selling.output), ctx.models,
                                                 ctx.store))
    except Exception:  # noqa: BLE001
        pass
    return [r for r in done if not r.cached]


# "unsure": the recognizer hears other words than the caption's, which is mostly the transcript being wrong there
# (2026-12-01: 「去穿一具显腿戏」 went out as a caption)
NOT_CLEAN = ("bad", "unsure")


def without_bad(plan: Plan, enough_ms: float) -> Plan:
    """Without the middle lines that don't say what their caption says and can't be cut to, the longest last,
    while the video stays long enough. The opening and the ending are the reviewer's call."""
    shots = list(plan.shots)
    for s in sorted(plan.shots[1:-1], key=lambda s: s.duration_ms):
        if s.heard in NOT_CLEAN and sum(x.duration_ms for x in shots) - s.duration_ms >= enough_ms:
            shots.remove(s)
    return plan.model_copy(update={"shots": shots})


def _listen_ahead(ctx: RunContext, state: RunState, quotes: list) -> None:
    """Start the listening check for these lines in the background (it takes 20-60 s): match_assets then finds
    it done, or waits for the rest of it."""
    clauses = {c.i: c for c in load(ctx, state, "clauses", Transcript).lines}
    lines = [(q.seq, q.asset_id, cut_points(clauses, q.line_ids, ctx.rules, getattr(ctx.asr, "quietest", None),
                                            q.asset_id), q.text) for q in quotes]
    threading.Thread(target=listen_to, args=(ctx, lines), name="listen-ahead", daemon=True).start()


LOOK_AHEAD = 8  # stretches of the replay looked at ahead of time for each line


def _look_ahead(ctx: RunContext, state: RunState, quotes: list) -> None:
    """Whether she is in the picture where matching will want B-roll: the moments she is seen in the product
    nearest to each line (replay_broll tries them in that order). In the background, about 1 s each."""
    ahead = getattr(ctx.frames, "look_ahead", None)
    if not ahead or not state.get("frame_tags"):
        return
    clauses = {c.i: c for c in load(ctx, state, "clauses", Transcript).lines}
    tags = load(ctx, state, "frame_tags", FrameTags).tags
    for kinds, most in ((WORN_TYPES[:1], LOOK_AHEAD), (WORN_TYPES[1:], 1)):
        for q in quotes:
            at = clauses[q.line_ids[0]].start_ms
            good = sorted((t.at_ms for t in tags if t.asset_id == q.asset_id and t.shot_type in kinds
                           and t.product_visible == "clear" and t.same_item == "yes"), key=lambda x: abs(x - at))
            near = list(dict.fromkeys(x // BROLL_LOOK_MS for x in good))[:most]
            ahead(q.asset_id, [broll_window(n) for n in near])


# 商品特写 version (RunOptions.closeups): what a line talks about → the close-ups that show it, best first.
# Specific words only: 「毛衣」 is not about fabric (2026-11-28: a styling line got a fabric close-up)
CLOSEUPS = [
    (("面料", "料子", "手感", "质感", "摸起来", "摸在", "软糯", "超级软", "又软", "毛感", "绒感", "羊毛", "毛呢", "厚实", "轻薄", "克重", "垂感",
      "亲肤", "白鸭绒", "鹅绒", "毛领", "狐狸毛", "兔毛"), ("detail_fabric", "detail_fit", "flat_lay")),
    (("颜色", "显白", "提亮", "肤色", "色差", "色调"), ("detail_color", "hanging", "flat_lay", "detail_fabric")),
    (("版型", "廓形", "肩线", "领子", "翻领", "袖子", "袖口", "下摆", "门襟", "口袋", "扣子", "纽扣", "磁吸", "摁扣", "拉链", "做工", "细节", "走线", "剪裁"),
     ("detail_fit", "flat_lay", "hanging")),
]
INSERT_FROM_MS = 4000  # a line at least this long can cut to a close-up near its end, the voice running on
GENERIC_FROM_MS = 5000  # and one at least this long gets a close-up of the product even if it isn't about a detail


def closeup_kinds(line: str) -> tuple[str, ...]:
    for words, kinds in CLOSEUPS:
        if any(w in line for w in words):
            return kinds
    return ()


GENERIC_CLOSEUPS = ("detail_fabric", "hanging", "flat_lay", "detail_fit")  # the product itself
STYLING_CLOSEUPS = ("flat_lay",)  # flat-lays are often the outfit laid out: the coat with the trousers


# What she says → the parts a clip must show (agents/parts.PARTS). A line about the collar got whichever detail clip
# came first in the table, the hem as likely as the collar (2026-12-04): clips are ranked by the parts they show.
PART_WORDS = {
    "领口": ("领子", "领口", "毛领", "狐狸毛", "兔毛", "圆领", "V领", "v领", "翻领", "领型", "娃娃领", "高领", "船领"),
    "袖口": ("袖口", "袖子", "喇叭袖", "泡泡袖"), "袖子": ("袖子", "袖型", "落肩"),
    "下摆": ("下摆", "衣摆", "开叉"), "纽扣": ("扣子", "纽扣", "摁扣", "磁吸", "磁吸扣", "珍珠扣", "牛角扣", "猪皮扣", "排扣"),
    "拉链": ("拉链", "双拉头", "门襟"), "口袋": ("口袋",), "帽子": ("帽子", "连帽", "帽型"),
    "腰头": ("腰头", "松紧腰", "腰带", "腰围"), "裤脚": ("裤脚", "裤腿", "微喇", "喇叭"),
    "面料纹理": ("面料", "料子", "手感", "纹理", "毛感", "绒感", "质感", "纱线", "摸起来", "摸在手里", "羽绒", "白鸭绒", "鹅绒", "充绒", "蓬松", "水珠", "防泼水"),
    "花边": ("花边", "蕾丝", "钩花"), "背面": ("背后", "后背", "背面"), "印花": ("印花", "图案", "刺绣"),
    "内里": ("内里", "磨毛", "里布"),
}


def wanted_parts(words: str) -> set[str]:
    """The parts a line talks about."""
    return {part for part, said in PART_WORDS.items() if any(w in (words or "") for w in said)}


def footage_rank(found: list, wanted: set[str]) -> list:
    """`found` with the clips that show the most of `wanted` first; among those, the ones whose main subject it is (the
    describer lists the most prominent part first) and the most focused (fewer other parts in view): a collar close-up
    before a whole flat-lay that has the collar in it. Stable: the library's order among equals."""
    if not wanted:
        return found

    def key(f):
        parts = f[1].parts or []
        return -len(wanted & set(parts)), parts[0] not in wanted if parts else True, len(parts)

    return sorted(found, key=key)


def _find(ctx: RunContext, product: str, colors: list[str], kind: str | None, ms: int, named: str | None,
          words: str = "") -> list:
    """The library's footage; when the line names a colour, only footage of that colour (the library
    drops its colour filter when no footage carries the names asked for: right for the product's own
    colours, wrong for a colour the anchor names). When `words` name parts (PART_WORDS), the clips that show them come
    first, of any shot type: a collar close-up filed as hanging beats a hem close-up filed as detail_fit."""
    from ..workers.pilot import _same_color

    def library(k):
        got = ctx.library.find(product, colors, k, ms)
        if ctx.rules.showcase_packaging:
            recorded = getattr(getattr(ctx, "catalog", None), "model_footage", lambda _: {})
            confirmed_models = {path for group in recorded(product).values() for path in group}
            got = [f for f in got if f[1].shot_type not in ("look_full", "look_half", "detail_match")
                   or f[0] in confirmed_models]
        return [f for f in got if f[1].color and _same_color(f[1].color, named)] if named else got

    found = library(kind)
    wanted = wanted_parts(words)
    if not wanted:
        return found
    showing = [f for f in footage_rank(library(None), wanted) if wanted & set(f[1].parts or [])]
    if not showing:
        return found
    keys = {(a, r.start_ms) for a, r in showing}
    return showing + [f for f in found if (f[0], f[1].start_ms) not in keys]


def closeup_footage(ctx: RunContext, product, shot, worn_ok: bool = False, generic: bool = False) -> list:
    """Close-up footage for what this line talks about (fabric, colour, cut and details), or []. A line
    about styling never gets one as its whole picture; one about how it looks worn only as an insert
    (`worn_ok`). As an insert, a styling line gets a flat-lay, and with `generic` a line about something
    else gets any close-up of the product (2026-11-28 review: "more footage of the product itself").
    A colour the line names must match."""
    line = shot.line or shot.caption or ""
    styling = any(w in line for w in STYLING_WORDS) or shot.shot_type == "detail_match"
    if styling and not worn_ok:
        return []
    if needs_worn(shot) and not worn_ok:
        return []
    named = named_color(line, product.colors)
    colors = [named] if named else product.colors
    kinds = STYLING_CLOSEUPS if styling else closeup_kinds(line) or (GENERIC_CLOSEUPS if generic else ())
    for kind in kinds:
        if found := _find(ctx, product.name, colors, kind, shot.duration_ms, named, line):
            return found
    return []


def with_insert(ctx: RunContext, product, shot, live: Speech, used: list) -> Shot | None:
    """The live picture for most of the line, then a close-up of what it talks about for its last
    1.5-2.5 s, her voice running through (商品特写 version). None when the line is too short, not about
    a detail, or there is no unused close-up."""
    if shot.duration_ms < INSERT_FROM_MS:
        return None
    cut = min(2500, max(1500, shot.duration_ms * 35 // 100))
    found = closeup_footage(ctx, product, shot, worn_ok=True, generic=False)  # only for what the line names (2026-12-04)
    # an unused clip; else a later stretch of one already on screen (the same angle, another moment)
    options = [(a, r.start_ms) for a, r in found if r.end_ms - r.start_ms >= cut]
    options += [(a, r.start_ms + k * cut) for a, r in found for k in range(1, 4) if r.start_ms + (k + 1) * cut <= r.end_ms]
    for asset, start in options:
        if any(a == asset and start < y and x < start + cut for a, x, y in used):  # that moment is on screen
            continue
        used.append((asset, start, start + cut))
        return shot.model_copy(update={
            "clip": ClipRef(asset_id=live.asset_id, in_ms=live.in_ms, out_ms=live.in_ms + shot.duration_ms - cut),
            "cutaways": [ClipRef(asset_id=asset, in_ms=start, out_ms=start + cut)], "speech": live})
    return None


# ---- beats: the picture changes every 1-3 s, on the words -----------------------------------------
# 2026-11-30, the shop's own finished videos: a shot every 1.6 s on average (0.7-3.1 s), the voice
# running straight across the cuts; a detail named → that detail in close-up, styling → the anchor
# wearing it, otherwise her own picture. Ours held one live picture for 6-8 s, which read as rigid.
BEAT_MS = (1700, 2600)  # shortest and longest beat: a whole gesture (the published videos: 2-3 s a picture). 1700
# (1.36 s at 1.25x), 2026-12-04: two of the three reference edits never show a picture under 1.7 s; ours flashed 0.8-1 s close-ups
BEATS_FROM_MS = 2400  # a line at least this long is split into beats
MAX_PICTURE_MS = 3800  # two phrases share a picture only up to this (3 s at 1.25x; 3200 left 0.7-1 s stubs once
# BEAT_MS[0] was 1700, 2026-12-04: the editors average 3.2 s a picture)
OPENING_BEAT_MS = 1700  # the opening's first beat: her, saying the hook, long enough to register
NOT_LIVE_IN_A_ROW = 2  # then back to her own picture for a beat
STEPS_OUT_MS = 500
MIN_PHRASE_MS = 400
COLOR_WORDS = ("颜色", "色系", "色调", "这个色")
APART_MS = 3000  # replay pictures come from moments at least this far apart
FOOTAGE_MIX = (0.25, 0.30, 0.35)  # separately shot product footage in a video: prioritizes voiceover-matched details first
# 2026-12-04: the reference edits keep her on screen 94-100 % of the time (0-6 % without her); ours spent 9-31 % on
# product close-ups (0.15-0.35 here, after the shop's older edits). Close-ups now come where she names a detail
# (PART_WORDS ranks them), so fewer are needed
SAME_OUTFIT_MS = 900_000  # other replay pictures come from this near: the same outfit and light
FOOTAGE_SHARE = 0.12  # light generic fallback only after long stretches without a matched detail cutaway
SPEED_ROOM = 1.38  # a 22 fps replay picture played at 30 uses up to this much more footage
PAIRING_WORDS = ("搭", "配")  # what to wear it with; the other styling words are about how it looks on


def beat_spans(clauses: dict, line_ids: list[int], live, length: int, first_ms: int = BEAT_MS[0]) -> list[tuple]:
    """(start, end, words) per beat, offsets in the shot: a new beat where a clause starts; beats under
    BEAT_MS[0] join the next one (the last joins the one before), beats over BEAT_MS[1] are split evenly.
    The first beat is at least `first_ms`."""
    marks = [(0, "")]
    for i in line_ids:
        c = clauses.get(i)
        if c is None:
            continue
        off = c.start_ms - live.in_ms
        if off <= marks[-1][0]:
            marks[-1] = (marks[-1][0], marks[-1][1] + c.text)
        elif off < length:
            marks.append((off, c.text))
    spans = [[a, b, t] for (a, t), (b, _) in zip(marks, [*marks[1:], (length, "")], strict=True)]
    out: list[list] = []
    for a, b, t in spans:
        if out and out[-1][1] - out[-1][0] < (first_ms if len(out) == 1 else BEAT_MS[0]):
            out[-1][1], out[-1][2] = b, out[-1][2] + t  # too short: runs on into this clause
        else:
            out.append([a, b, t])
    if len(out) > 1 and out[-1][1] - out[-1][0] < BEAT_MS[0]:
        a, b, t = out.pop()
        out[-1][1], out[-1][2] = b, out[-1][2] + t
    beats = []
    for a, b, t in out:
        if not beats and b - a > BEAT_MS[1] and b - a - first_ms >= BEAT_MS[0]:  # the first beat keeps its length
            beats.append((a, a + first_ms, t))
            a = a + first_ms
        n = -(-(b - a) // BEAT_MS[1])
        step = (b - a) // n
        beats += [(a + k * step, b if k == n - 1 else a + (k + 1) * step, t) for k in range(n)]
    return beats


def _spread(ctx: RunContext, asset_id: str, clause) -> list[Word]:
    """A clause without word times: its characters, spread over the time she is heard in it (not over her
    pauses: a caption timed into one was cut away with it)."""
    from ..finish import said

    gaps = []
    if pauses := getattr(ctx.asr, "inner_pauses", None):
        try:
            gaps = pauses(asset_id, clause.start_ms, clause.end_ms)
        except Exception:  # noqa: BLE001
            pass
    voiced, at = [], clause.start_ms
    for a, b in gaps:
        if a > at:
            voiced.append((at, min(a, clause.end_ms)))
        at = max(at, b)
    if at < clause.end_ms:
        voiced.append((at, clause.end_ms))
    voiced = [(a, b) for a, b in voiced if b > a] or [(clause.start_ms, clause.end_ms)]
    total, text = sum(b - a for a, b in voiced), said(clause.text)

    def when(share: float) -> int:
        left = share * total
        for a, b in voiced:
            if left <= b - a:
                return int(a + left)
            left -= b - a
        return voiced[-1][1]

    n = max(1, len(text))
    return [Word(w=ch, start_ms=when((k + 0.01) / n), end_ms=when((k + 1) / n)) for k, ch in enumerate(text)]


EDGE_SILENCE_MS = 450  # more than this before the first word or after the last is dead air


def without_silence(ctx: RunContext, asset_id: str, window: tuple[int, int]) -> tuple[int, int]:
    """The cut without dead air at its ends (2026-12-01: a closing line began with 1.7 s of her saying nothing)."""
    pauses, (start, end) = getattr(ctx.asr, "inner_pauses", None), window
    try:
        found = pauses(asset_id, start, end) if pauses else []
    except Exception:  # noqa: BLE001  not measured: as it is
        return window
    for a, b in found:
        if a <= window[0] + 60 and b - window[0] > EDGE_SILENCE_MS:
            start = b - 150
        if b >= window[1] - 60 and window[1] - a > EDGE_SILENCE_MS:
            end = a + 300
    return (start, end) if end - start >= 800 else window


UNSAID = re.compile(r"^字幕里的「(.+?)」没有说$")
CAPTION_GAP = r"[\s，,。、！!？?；;：:…~～]*"
PIECE_SEP = "\N{SYMBOL FOR UNIT SEPARATOR}"  # between caption pieces while words are taken out across them


def unsaid_out(shot):
    """The shot with caption words she didn't say taken out of its caption, when that is all the listening found wrong
    (two hearings agree, edges.Verdict.inside). The transcript put 「不能包，就是」 in 亦安时予's opening line; the caption
    showed words nobody hears, and the line could not be dropped (2026-12-07). Her sound is not touched."""
    if shot.heard != "bad" or not shot.heard_note:
        return shot
    found = [UNSAID.match(p) for p in shot.heard_note.split("；")]
    if not all(found):
        return shot  # something else is wrong too: the cut, a clipped word
    caption, joined = shot.caption, PIECE_SEP.join(shot.caption_cues)
    for m in found:
        pattern = CAPTION_GAP.join(re.escape(ch) for ch in m.group(1))
        if not re.search(pattern, caption):
            return shot  # the caption says it otherwise (proofread): leave it to a person
        caption = re.sub(pattern, "", caption, count=1)
        # in the pieces as one: the words may run across two of them; the boundaries they held stay
        piece = ("[" + PIECE_SEP + CAPTION_GAP[1:]).join(re.escape(ch) for ch in m.group(1))
        joined = re.sub(piece, lambda x: PIECE_SEP * x.group(0).count(PIECE_SEP), joined, count=1)
    cues = [c for c in joined.split(PIECE_SEP) if c.strip("，,。、 ")] if shot.caption_cues else []
    merged: list[str] = []
    for c in cues:  # a piece left one character long goes with the next: 「你」 alone flashed by
        if merged and len(merged[-1].strip("，,。、 ")) < 2:
            merged[-1] = merged[-1].strip("，,。、 ") + c
        else:
            merged.append(c)
    cues = merged
    return shot.model_copy(update={"caption": caption.strip("，, "), "caption_cues": cues, "heard": "fixed",
                                   "heard_note": "字幕删去没说的「" + "」「".join(m.group(1) for m in found) + "」"})


def settle(ctx: RunContext, plan: Plan, heard: dict) -> tuple[dict, dict]:
    """(windows, what was heard) after dead air is trimmed and no moment is used twice. Every cut that this changes
    is listened to as it now is, and taken only if it is as clean: a cut nobody has heard is never used (2026-12-01:
    the trimming ran after the check and took the 实 of 厚实 and the 色 of 染色)."""
    was = {s.seq: (heard[s.seq]["start"], heard[s.seq]["end"]) for s in plan.shots if s.seq in heard}
    assets, lines = {s.seq: s.source_asset_id for s in plan.shots}, {s.seq: s.line for s in plan.shots}
    separate = apart(was, assets)
    want = {seq: without_silence(ctx, assets[seq], w) for seq, w in separate.items()}
    windows, out = dict(was), dict(heard)
    for step in (want, separate):  # trimmed; if that doesn't sound right, at least apart
        todo = [(seq, assets[seq], w, lines[seq]) for seq, w in step.items() if w != windows[seq] and windows[seq] == was[seq]]
        for seq, r in listen_to(ctx, todo, judge=True).items():
            if r["status"] == "ok" or (step is separate and separate[seq] != was[seq]):  # never the same moment twice
                windows[seq], out[seq] = step[seq], {**r, "status": r["status"] if r["status"] != "ok" else "fixed"}
    return windows, out


def apart(windows: dict[int, tuple[int, int]], assets: dict[int, str]) -> dict[int, tuple[int, int]]:
    """No moment of the replay twice: bringing back clipped words at both sides of one cut could make two lines
    share half a second, and the viewer heard it twice (2026-12-01)."""
    out = dict(windows)
    for i in out:
        for j in out:
            if i != j and assets[i] == assets[j] and out[i][0] < out[j][0] < out[i][1] <= out[j][1]:
                out[i] = (out[i][0], out[j][0])
    return out


def with_phrases(ctx: RunContext, shot, window: tuple[int, int], clauses: dict):
    """The shot with its caption phrases and when each starts: captions and pictures both change there, so
    no cut falls inside a phrase (2026-11-30 review). As it is without word times."""
    from ..finish import cue_times, cues_from_words, said
    from ..agents.captions import fits, mend

    lines = [clauses[i] for i in shot.source_line_ids if i in clauses]
    if not lines or not all(getattr(c, "end_ms", None) for c in lines):
        return shot
    # without word times (a hiccup of the recognizer) a clause's characters are spread over its time
    words = [(w.w, w.start_ms - window[0], w.end_ms - window[0]) for c in lines
             for w in (c.words or _spread(ctx, shot.source_asset_id, c))]
    exact = len(shot.char_at) == len(said(shot.caption)) > 0  # listened to as cut: when each character is said
    if exact:
        ends = [*shot.char_at[1:], window[1]]
        words = [(ch, x - window[0], max(x + 1, y) - window[0])
                 for ch, x, y in zip(said(shot.caption), shot.char_at, ends, strict=True)]
    most = ctx.rules.caption_cue_chars
    cues, by = mend([c for c in shot.caption_cues], most), "model"
    if not cues and len(said(shot.caption)) <= most + 1:
        cues = [shot.caption.strip("，,。 ")]
    if not fits(cues, shot.caption, most + 1):
        if said("".join(w for w, _, _ in words)) != said(shot.caption):
            return shot
        cues, by = mend(cues_from_words(words, most), most), "code"
    duration = window[1] - window[0]
    timed = cue_times(cues, words, duration)
    if len(timed) != len(cues):
        return shot
    at, quietest = [0], getattr(ctx.asr, "quietest", None)
    for _, a, _ in timed[1:]:  # on the quietest moment near it: the recognizer's times are off by 100 ms or so
        if quietest:
            try:
                a = quietest(shot.source_asset_id, window[0] + a - 110, window[0] + a + 110) - window[0]
            except Exception:  # noqa: BLE001
                pass
        at.append(max(at[-1] + 1, min(a, duration - 1)))
    for k in range(1, len(at)):  # snapping (or a clause without word times) may squeeze a phrase: give it time
        end = at[k + 1] if k + 1 < len(at) else duration
        if at[k] - at[k - 1] < MIN_PHRASE_MS and end - at[k - 1] >= 2 * MIN_PHRASE_MS:
            at[k] = at[k - 1] + MIN_PHRASE_MS
    for k in range(len(at) - 1, 0, -1):
        end = at[k + 1] if k + 1 < len(at) else duration
        if end - at[k] < MIN_PHRASE_MS and end - at[k - 1] >= 2 * MIN_PHRASE_MS:
            at[k] = end - MIN_PHRASE_MS
    return shot.model_copy(update={"caption_cues": cues, "cue_at": at, "cues_by": by})


def phrase_beats(cues: list[str], at: list[int], length: int, first_ms: int = BEAT_MS[0]) -> list[tuple]:
    """(start, end, words) per picture: whole phrases, at least BEAT_MS[0] (the first `first_ms`); a short
    one at the end joins the one before."""
    out: list[list] = []
    for c, a, b in zip(cues, at, [*at[1:], length], strict=True):
        if out and out[-1][1] - out[-1][0] < (first_ms if len(out) == 1 else BEAT_MS[0]) and b - out[-1][0] <= MAX_PICTURE_MS:
            out[-1][1], out[-1][2] = b, out[-1][2] + c
        else:
            out.append([a, b, c])
    if len(out) > 1 and out[-1][1] - out[-1][0] < BEAT_MS[0] and out[-1][1] - out[-2][0] <= MAX_PICTURE_MS:
        a, b, t = out.pop()
        out[-1][1], out[-1][2] = b, out[-1][2] + t
    return [tuple(x) for x in out]


FOOTAGE_BEAT_MS = (1500, 2400, 3000)  # shortest, usual and longest picture of footage under a voice-over
RELATED = {  # what else can be shown under a line that asks for this kind of picture, closest first
    "look_full": ("look_half", "hanging", "flat_lay"), "look_half": ("look_full", "hanging", "flat_lay"),
    "detail_fabric": ("detail_fit", "detail_color", "flat_lay"), "detail_color": ("detail_fabric", "hanging", "flat_lay"),
    "detail_fit": ("detail_fabric", "look_half", "hanging"), "detail_match": ("flat_lay", "look_full", "hanging"),
    "flat_lay": ("hanging", "detail_fabric"), "hanging": ("flat_lay", "detail_fabric"),
}


def cue_starts(cues: list[str], length: int) -> list[int]:
    """When each caption piece of a line of voice-over starts: by its share of the characters (the voice reads at an
    even pace). The pictures change on these too, so caption and picture change together."""
    total = sum(len(_norm(c)) for c in cues) or 1
    out, done = [], 0
    for c in cues:
        out.append(round(length * done / total))
        done += len(_norm(c))
    return out


def beat_lengths(text: str, length: int, cues: list[str] | None = None, lo: int = FOOTAGE_BEAT_MS[0],
                 aim: int = FOOTAGE_BEAT_MS[1], hi: int = FOOTAGE_BEAT_MS[2]) -> list[int]:
    """The pictures' lengths under one line of voice-over, each lo-hi ms (a little more either side to land on a
    pause), changing where the line pauses: where its caption pieces `cues` start, else at its punctuation, placed by
    its share of the characters. Elsewhere only when no pause fits. A line no longer than `hi` is one picture."""
    if length <= hi:
        return [length]
    parts = cues if cues and len(cues) > 1 else [p for p in re.split(r"(?<=[，。！？；：、,.!?;:…])", text) if _norm(p)]
    marks = set(cue_starts(parts, length)[1:])
    step = 100
    points = sorted({0, length, *marks, *range(step, length, step)})
    # a picture may run this much shorter or longer to change on a pause (the bar: 4.8 s at most)
    short, long = 300, 600

    def cost(a: int, b: int) -> float | None:
        n, pause = b - a, b == length or b in marks
        if not lo - (short if pause else 0) <= n <= hi + (long if pause else 0):
            return None
        return ((n - aim) / 1000) ** 2 + (0 if pause else 6)  # off a pause: the picture changes mid-phrase

    best: dict[int, tuple[float, int]] = {0: (0.0, -1)}
    for j, b in enumerate(points[1:], start=1):
        options = [(best[a][0] + c, a) for a in points[:j] if a in best for c in [cost(a, b)] if c is not None]
        if options:
            best[b] = min(options)
    if length not in best:  # nothing fits (a line under 2 x lo): halves
        return [length // 2, length - length // 2]
    cuts, at = [], length
    while at > 0:
        cuts.append(at)
        at = best[at][1]
    cuts = cuts[::-1]
    return [y - x for x, y in zip([0, *cuts[:-1]], cuts, strict=True)]


def footage_pictures(ctx: RunContext, product: str, shot, colors: list[str], named: str | None, found: list,
                     used: list) -> list[ClipRef]:
    """Material mode: the line's pictures, a new one at each of its pauses (beat_lengths), every one a moment of the
    product's footage not on screen yet, alternating the kind the line asks for with a related one. One picture held
    over a whole line was 5-11 s of one shot (2026-12-03: every picture of a video failed the 4.8 s bar)."""
    own = found
    other = [f for kind in RELATED.get(shot.shot_type, ()) for f in _find(ctx, product, colors, kind, 0, named)]
    anything = _find(ctx, product, colors, None, 0, named)
    opening_views = ([f for kind in ("look_full", "look_half", "hanging", "flat_lay")
                      for f in _find(ctx, product, colors, kind, 0, named)]
                     if shot.seq == 1 else [])
    out: list[ClipRef] = []
    for k, ms in enumerate(beat_lengths(shot.line or shot.caption or "", shot.duration_ms, shot.caption_cues)):
        if shot.seq == 1 and k == 0 and opening_views:
            pools = [opening_views, own, other, anything]
        else:
            pools = [own, other, anything] if k % 2 == 0 or not other else [other, own, anything]
        prev_asset = out[-1].asset_id if out else None
        got = None
        if prev_asset:
            got = next((g for pool in pools if pool
                        for g in [_unused([f for f in pool if f[0] != prev_asset], ms, used)] if g), None)
        if got is None:
            got = next((g for pool in pools if pool for g in [_unused(pool, ms, used)] if g), None)
        if got is None:  # every moment is on screen already: the least shown one again, never past its end
            longest = max(found or anything, key=lambda f: f[1].end_ms - f[1].start_ms, default=None)
            if longest is None:
                break
            a, r = longest
            got = (a, r.start_ms)
            ms = min(ms, r.end_ms - r.start_ms)
        out.append(ClipRef(asset_id=got[0], in_ms=got[1], out_ms=got[1] + ms))
    return out


def footage_budget(run_id: str, plan: Plan) -> float:
    """How much product footage this video takes: a share that varies from video to video, as the published ones do
    (8 of 163 shots are clearly filmed elsewhere, in 3 of 15 videos, up to 27 % of one; many more can't be told)."""
    share = FOOTAGE_MIX[sum(map(ord, run_id)) % len(FOOTAGE_MIX)]
    return share * sum(s.duration_ms for s in plan.shots)


def _unused(found: list, ms: int, used: list) -> tuple[str, int] | None:
    """A moment of `ms` from the footage `found` that isn't on screen yet (`used`: (asset, start, end))."""
    times = {a: sum(a == x for x, _, _ in used) for a, _ in found}  # another clip before another moment of one
    options = sorted(((times[a] + k, a, r.start_ms + k * ms) for a, r in found for k in range(0, 6)
                      if r.start_ms + (k + 1) * ms <= r.end_ms), key=lambda o: o[0])
    for _, asset, start in options:
        if not any(a == asset and start < y and x < start + ms for a, x, y in used):
            used.append((asset, start, start + ms))
            return asset, start
    return None


def beat_pictures(ctx: RunContext, req, shot, live: Speech, clauses: dict, tags: list, taken: list,
                  used: list, opening: bool = False, show_her: bool = True, worn: str | None = None, sure: bool = True,
                  so_far_ms: int = 0, budget_ms: float | None = None) -> tuple[object, list[str]] | None:
    """The shot with its picture split into beats (clip + cutaways), and what each beat shows; None when
    the line is too short to split, or (`show_her` off: her picture at these words doesn't show the product)
    when a beat can't be covered without her. Her own picture is always the synced moment of the replay, so
    her lips match the words; the voice runs on unbroken under every beat. Two beats of her in a row stay two
    pictures: the finish gives them clearly different sizes. `worn`: the colour she has on, for everything
    shown with her (`sure`: seen in this line's own frames, not only in the rest of the video). `so_far_ms`: how long the video is before this line; while close-ups are under
    FOOTAGE_SHARE of it, they come first."""
    if shot.duration_ms < BEATS_FROM_MS:
        return None
    first = OPENING_BEAT_MS if opening else BEAT_MS[0]
    spans = (phrase_beats(shot.caption_cues, shot.cue_at, shot.duration_ms, first) if shot.cue_at
             else beat_spans(clauses, shot.source_line_ids, live, shot.duration_ms, first))
    if len(spans) < 2:
        return None
    product, closeups = req.product, req.options.closeups
    pics, kinds, run = [], [], 0

    face, clear = getattr(ctx.frames, "face", None), getattr(ctx.frames, "clear", None)

    def picture(wants: list, ms: int, named, need_face: bool = False, sharp: bool = False) -> tuple[ClipRef, str] | None:
        color = named or worn
        for source, want in wants:
            if source == "footage":
                if budget_ms is not None and sum(y - x for _, x, y in used) + ms > budget_ms:
                    continue  # this video's share of product footage is used up
                if (color is None or not (named or sure)) and len(product.colors) > 1 and any(w in words for w in COLOR_WORDS):
                    continue  # she talks about one of several colours, and which one isn't known
                found = _find(ctx, product.name, [color] if color else product.colors, want, ms, color, words)
                got = _unused(found, ms, used)
                if got:
                    return ClipRef(asset_id=got[0], in_ms=got[1], out_ms=got[1] + ms), want or "footage"
                continue
            apart = [(x - APART_MS, y + APART_MS) for x, y in taken]  # not the next moment of one just shown
            for length, off in ((int(ms * SPEED_ROOM), apart), (ms, apart), (ms, list(taken))):  # room: plays smoothly
                for _ in range(4):
                    pieces = replay_broll(ctx, tags, shot.model_copy(update={"duration_ms": length}), live, color, off)
                    if not pieces or pieces[0][1] - pieces[0][0] < length:
                        break
                    x = pieces[0][0]
                    if (need_face and face and not face(live.asset_id, x + ms // 2)) or (
                            sharp and clear and not clear(live.asset_id, x)):
                        off = [*off, pieces[0]]
                        continue
                    taken.append((x, x + length))
                    return ClipRef(asset_id=live.asset_id, in_ms=x, out_ms=x + ms, room_ms=length - ms), "replay"
        return None

    generic = [("footage", g) for g in GENERIC_CLOSEUPS] if closeups else []
    for k, (a, b, words) in enumerate(spans):
        ms, got = b - a, None
        named = named_color(words or shot.line, product.colors)
        short = sum(y - x for _, x, y in used) < FOOTAGE_SHARE * (so_far_ms + a)
        blurred = opening and not k and clear is not None and not clear(live.asset_id, live.in_ms)
        if blurred:  # the words stay, over a clear picture of her posing or of the product (2026-12-01 review)
            got = picture([("replay", None), *[("footage", d) for d in closeup_kinds(words)], *generic, ("footage", None)],
                          ms, named, sharp=True)
        elif k and run < NOT_LIVE_IN_A_ROW or not show_her:
            detail = closeup_kinds(words)
            styling = any(w in words for w in STYLING_WORDS)
            wants = []
            if detail and closeups:
                wants = [("footage", d) for d in detail]
            elif styling:  # worn elsewhere in the replay; a flat-lay (the outfit laid out) only for pairing
                pairing = any(w in words for w in PAIRING_WORDS)
                wants = [("replay", None)] + ([("footage", "flat_lay")] if closeups and pairing else [])
            elif not kinds or kinds[-1] == "live":  # alternate with her own picture, and her look with the product
                # a close-up of the product only where she talks of what it shows (above), or none was seen for long:
                # close-ups dealt out in turn made a slide show (2026-12-01 review)
                wants = generic + [("replay", None)] if short else [("replay", None)]
            elif short:
                wants = generic
            if k or not opening:
                got = picture(wants, ms, named, need_face=ctx.limits.phrases)
        if got is None and (not show_her or _steps_out(ctx, live, a, b)):  # anything of the product rather than that
            got = picture([("replay", None), *generic, *([("footage", None)] if closeups or not show_her else [])],
                          ms, named, need_face=opening and not k)
            if got is None and not show_her and not kinds and not ctx.limits.phrases:
                return None
        if got and got[1] not in ("replay", "live") and kinds[-2:] and all(
                x not in ("replay", "live") for x in kinds[-2:]) and len(kinds) >= 2:
            got = None  # two close-ups in a row: back to her, whatever she holds
        # otherwise her, at the moment she says these words
        pic, kind = got or (ClipRef(asset_id=live.asset_id, in_ms=live.in_ms + a, out_ms=live.in_ms + b), "live")
        run = 0 if kind == "live" else run + 1
        pics.append(pic)
        kinds.append(kind)
    if len(pics) < 2:
        return None
    return shot.model_copy(update={"clip": pics[0], "cutaways": pics[1:], "speech": live}), kinds


# ---- the try-on opening ---------------------------------------------------------------------------
# 2026-12-02, three of the shop's edits the manager called stronger (伦敦晚叙, 冰岛沉光, 野序逐光): each opens
# on the product worn, not on the anchor talking. 3-4 s of a model in the outfit, full length or half,
# posing or turning, in 2-6 pictures of 0.4-1.7 s, the hook running across them as a voice-over; only then
# her, talking. Ours opened on 1.7 s of her talking, often holding the product, which didn't draw anyone in.
TRY_ON_MS = 3000  # how long the opening shows the product worn before her own picture
TRY_ON_PICTURE_MS = 3000  # each picture of it: one held shot for the whole opening. 1 s pictures (three in 2.2 s, each
# a different spot and size) flickered and lost viewers (2026-12-03 review); the editors hold one full-length shot
TRY_ON_MIN = 1  # one moment of it worn is enough
TRY_ON_CARRY_LEAST_MS = 400  # the try-on carried on into the line after a short hook: ends on a phrase this far in
TRY_ON_LEAST_MS = 800  # what is left of TRY_ON_MS after the hook line: on into the next line only from this much
TRY_ON_PICTURE_LEAST_MS = 1500  # of the replay, each picture of it worn at least (1.2 s on screen at 1.25x)
BUSY_HANDS = ("低头", "织物", "衣物", "拿起", "举起", "手里")  # handling something else: other moments first


def try_on_opening(ctx: RunContext, req, shot, live: Speech, tags: list, taken: list, used: list,
                   worn: str | None, want_ms: int = TRY_ON_MS) -> tuple[object, list[str], int] | None:
    """(shot, what each picture shows, how long the product worn is shown): the shot as a montage of the product
    worn for its first `want_ms`, then her own picture at the words to the end (a short hook line is all montage,
    and the next line takes the rest of TRY_ON_MS); None when fewer than TRY_ON_MIN pictures of it are found. Footage of a model wearing it (the
    library's look_full, then look_half) first, then moments of the replay where she wears it: clear, the same
    item, quiet (posing, not talking: her lips would say other words), in the picture and sharp, each at least
    APART_MS from the others and from anything on screen."""
    from ..workers.pilot import _same_color

    span = shot.duration_ms if shot.duration_ms < want_ms + BEAT_MS[0] else want_ms
    cued = live is not None and shot.cue_at and len(shot.cue_at) == len(shot.caption_cues)
    if cued and span < shot.duration_ms:  # her own picture comes back where a phrase starts, not inside one
        least = 1600 if want_ms >= 1600 else TRY_ON_CARRY_LEAST_MS  # the rest after a short hook line: from a phrase
        starts = [a for a in shot.cue_at if least <= a <= min(want_ms + BEAT_MS[0], shot.duration_ms - BEAT_MS[0])]
        if not starts and want_ms < 1600:  # no phrase to come back on: her own picture from the line's start
            return None  # (一帘竹吟, 2026-12-08: back to her mid-phrase, 2.5 s in, after a 2 s hook)
        span = min(starts, key=lambda a: abs(a - want_ms)) if starts else span
    n = max(TRY_ON_MIN, round(span / TRY_ON_PICTURE_MS))
    ms = span // n
    named = named_color(shot.line or "", req.product.colors)
    color = named or worn
    pics: list[tuple[ClipRef, str]] = []
    # Product and color tags alone cannot establish the identity of the person in a standalone shot.
    if not ctx.rules.showcase_packaging:
        for kind in WORN_TYPES:
            found = _find(ctx, req.product.name, [color] if color else req.product.colors, kind, ms, color)
            while len(pics) < n and (got := _unused(found, ms, used)):
                pics.append((ClipRef(asset_id=got[0], in_ms=got[1], out_ms=got[1] + ms), kind))
    elif live is not None:
        pics += _presenter_opening(ctx, req.product, live, ms, n, used)
        if not pics:
            catalogue = getattr(ctx.catalog, "model_footage", lambda _: {})
            model_assets = [asset for variant, assets in catalogue(req.product.name).items()
                            if not color or _same_color(variant, color) for asset in assets]
            pics += _catalogued_try_on(ctx.frames, model_assets, ms, n, used, "model_full")
            if not pics and getattr(ctx.frames, "face", None):
                # A confirmed model take may be deliberately framed at the knee for a top.
                pics += _catalogued_try_on(ctx.frames, model_assets, ms, n, used, "model_half",
                                          visible=lambda path, a, b: ctx.frames.face(path, a)
                                          and ctx.frames.face(path, b - 300))
    if len(pics) < n and live is not None:
        pics += standing_looks(ctx, live, tags, taken, color, ms, n - len(pics))
    if len(pics) < n and live is not None:
        pics += full_length_moments(ctx, live, tags, taken, color, ms, n - len(pics))
    if len(pics) < n and live is not None:
        face, clear, absent = (getattr(ctx.frames, k, None) for k in ("face", "clear", "absent"))
        stops = getattr(ctx.asr, "stops", None)
        room = int(ms * SPEED_ROOM)

        def quiet(a, b) -> bool:
            if not stops:
                return True
            try:
                silent = [s for k in range(a // MUTE_CHUNK_MS, (b - 1) // MUTE_CHUNK_MS + 1)
                          for s in _stops_of(ctx, live.asset_id, k)]
                return sum(max(0, min(b, y) - max(a, x)) for x, y in silent) >= MUTE_SHARE * (b - a)
            except Exception:  # noqa: BLE001
                return False

        def fits(a, b) -> bool:
            if any(a - APART_MS < y and x < b + APART_MS for x, y in taken):
                return False
            if not quiet(a, b):
                return False
            try:
                if absent and absent(live.asset_id, a, b, STEPS_OUT_MS):
                    return False
                if clear and not clear(live.asset_id, a):
                    return False
                return not face or bool(face(live.asset_id, (a + b) // 2))
            except Exception:  # noqa: BLE001
                return False

        good = [t for t in tags if t.asset_id == live.asset_id and t.shot_type in WORN_TYPES
                and t.product_visible == "clear" and t.same_item == "yes"
                and abs(t.at_ms - live.in_ms) <= SAME_OUTFIT_MS and not _distraction(t, ctx.rules.picture_distractions)
                and not (color and t.color and not _same_color(t.color, color))]
        # full length first, then the nearest to the line (the same light and hair)
        busy = lambda t: bool(t.action) and any(w in t.action for w in BUSY_HANDS)  # noqa: E731
        for t in sorted(good, key=lambda t: (t.shot_type != "look_full", busy(t), abs(t.at_ms - live.in_ms))):
            if len(pics) >= n:
                break
            a = max(0, t.at_ms - room // 2)
            if fits(a, a + room):
                taken.append((a, a + room))
                pics.append((ClipRef(asset_id=live.asset_id, in_ms=a, out_ms=a + ms, room_ms=room - ms), "replay_" + t.shot_type))
    if len(pics) < TRY_ON_MIN:
        return None
    pics = pics[:n]
    shown = span if len(pics) == n else ms * len(pics)
    if min(ms, shown - ms * (len(pics) - 1)) < TRY_ON_PICTURE_LEAST_MS:  # a flash, not a look at it: her own picture
        return None  # (一帘竹吟, 2026-12-09: 0.77 s of her carried on into the second line)
    clip, kind = pics[-1]  # the last picture takes what the even split left over
    pics[-1] = (clip.model_copy(update={"out_ms": clip.in_ms + shown - ms * (len(pics) - 1)}), kind)
    rest = []
    if live is not None and shot.duration_ms - shown >= BEAT_MS[0]:
        # then her, at the words, a new picture where each caption phrase starts (one held 6.7 s, 2026-12-02)
        marks = [shown]
        for a in sorted(shot.cue_at if cued else []):
            if a >= marks[-1] + BEAT_MS[0] and a <= shot.duration_ms - BEAT_MS[0]:
                marks.append(a)
        rest = [(ClipRef(asset_id=live.asset_id, in_ms=live.in_ms + a, out_ms=live.in_ms + b), "live")
                for a, b in zip(marks, [*marks[1:], shot.duration_ms])]
    if not rest:  # the last picture of it runs to the end of the line
        clip, kind = pics[-1]
        pics[-1] = (clip.model_copy(update={"out_ms": clip.in_ms + shot.duration_ms - ms * (len(pics) - 1)}), kind)
    clips = [c for c, _ in pics + rest]
    shown = shot.duration_ms if not rest else shown
    return (shot.model_copy(update={"clip": clips[0], "cutaways": clips[1:], "try_on_ms": shown,
                                    **({"speech": live} if live else {})}), [k for _, k in pics + rest], shown)


FULL_LOOK_MS = 360_000  # full-length moments are looked for this far either side of the hook line (the same outfit)
FULL_TAG_MS = 30_000  # a frame tag this near says what colour she has on there


def _presenter_opening(ctx, product, live, ms, count, used):
    """Use catalog-confirmed footage of this presenter, with a sharp first picture and a full standing figure."""
    footage = getattr(ctx.catalog, "presenter_footage", None)
    if not footage or not (assets := footage(product.name)):
        return []
    from ..workers.pilot import _same_color

    if product.colors and not all(_same_color(product.colors[0], color) for color in product.colors):
        return []  # a list of presenter files without a per-clip color mapping is only safe for one variant
    match = max((p for p in ctx.rules.replay_hosts if live.asset_id.startswith(p)), key=len, default=None)
    if match and ctx.rules.replay_hosts[match] != product.anchor:
        return []
    return _catalogued_try_on(ctx.frames, assets, ms, count, used, "presenter_full")


def _catalogued_try_on(frames, assets, ms, count, used, kind, visible=None):
    visible = visible or getattr(frames, "standing_full", None)
    sharp = getattr(frames, "clear", None)
    if not visible:
        return []
    out = []
    for asset in assets:
        for at in range(0, 9001, 1500):
            end = at + ms
            if any(a == asset and at < b and start < end for a, start, b in used):
                continue
            if visible(asset, at, end) and (not sharp or sharp(asset, at)):
                out.append((ClipRef(asset_id=asset, in_ms=at, out_ms=end), kind))
                used.append((asset, at, end))
                break
        if len(out) >= count:
            break
    return out


SEATED = ("坐",)  # a moment of her sitting shows the coat bunched up: never the opening's look at it
STANDING = ("走", "迈步", "站", "转身", "转圈", "正面")
TOWARDS = ("向镜头", "朝镜头", "走来", "迈步", "正面")  # walking at the camera, facing it: the editors' try-on shot
HANDS_FULL = ("拿着", "提着", "拎", "抱着", "举着")  # carrying something else across the picture
AWAY = ("背对", "背影")  # her back to the camera: the piece from behind, no face (寒屿清川, 2026-12-09)


def seated(tags: list, asset: str, at: int) -> bool:
    """Is she sitting there, by the nearest frame tag that says what she is doing?"""
    near = [t for t in tags if t.asset_id == asset and t.action and abs(t.at_ms - at) <= FULL_TAG_MS]
    return bool(near) and any(w in min(near, key=lambda t: abs(t.at_ms - at)).action for w in SEATED)


def _out_of_view(ctx: RunContext, asset: str, a: int, b: int) -> bool:
    """Is she out of the picture (or not seen whole) somewhere in this full-length moment? The person segmenter when
    there is one (`frames.standing`); the face and body detectors behind `absent` lose her at full length."""
    standing, absent = (getattr(ctx.frames, k, None) for k in ("standing", "absent"))
    whole = standing(asset, a, b) if standing else None
    if whole is not None:
        return not whole
    return bool(absent and absent(asset, a, b, STEPS_OUT_MS))


def standing_looks(ctx: RunContext, live: Speech, tags: list, taken: list, color: str | None, ms: int,
                   want: int) -> list[tuple[ClipRef, str]]:
    """Up to `want` moments the look step saw her standing in it head to foot (look_full, clear, the same item, the
    colour named or worn), walking at the camera first: the editors open on her standing in the piece. 人间晚秋
    (2026-12-08) opened on her sitting side-on, the nearest head-to-foot moment (frames.full_length), while the tags
    had 「双手插兜向镜头走来」 two minutes on. From afar her lips can't be read, so not checked for silence."""
    from ..workers.pilot import _same_color

    clear = getattr(ctx.frames, "clear", None)
    room = int(ms * SPEED_ROOM)
    good = [t for t in tags if t.asset_id == live.asset_id and t.shot_type == "look_full"
            and t.product_visible == "clear" and t.same_item == "yes" and t.action
            and not any(w in t.action for w in SEATED + AWAY) and any(w in t.action for w in STANDING)
            and abs(t.at_ms - live.in_ms) <= SAME_OUTFIT_MS and not _distraction(t, ctx.rules.picture_distractions)
            and not (color and t.color and not _same_color(t.color, color))]
    out = []
    # facing the camera first, then her hands free (not holding up a scarf or shoes: 2026-12-09), then the nearest
    for t in sorted(good, key=lambda t: (not any(w in t.action for w in TOWARDS),
                                         any(w in t.action for w in BUSY_HANDS + HANDS_FULL), abs(t.at_ms - live.in_ms))):
        if len(out) >= want:
            break
        x = max(0, t.at_ms - room // 2)
        if any(x - APART_MS < y and p < x + room + APART_MS for p, y in taken):
            continue
        try:
            if _out_of_view(ctx, live.asset_id, x, x + room) or (clear and not clear(live.asset_id, x)):
                continue
        except Exception:  # noqa: BLE001
            continue
        taken.append((x, x + room))
        out.append((ClipRef(asset_id=live.asset_id, in_ms=x, out_ms=x + ms, room_ms=room - ms), "replay_full"))
    return out


def full_length_moments(ctx: RunContext, live: Speech, tags: list, taken: list, color: str | None, ms: int,
                        want: int) -> list[tuple[ClipRef, str]]:
    """Up to `want` pictures of her standing back in the outfit, seen head to foot (frames.full_length), nearest to
    the hook line first: the closest the replay comes to the editors' try-on shots, as no footage of the product
    worn exists (2026-12-03: none of 586 product clips shows it on anyone). Each in the picture, clear, wearing
    the colour named or worn (by the nearest frame tag, when one is near), APART_MS from the others. Not checked
    for silence: from that far her lips can't be read."""
    from ..workers.pilot import _same_color

    full, clear = (getattr(ctx.frames, k, None) for k in ("full_length", "clear"))
    if full is None:
        return []
    try:
        runs = full(live.asset_id, max(0, live.in_ms - FULL_LOOK_MS), live.in_ms + FULL_LOOK_MS)
    except Exception:  # noqa: BLE001
        return []
    room = int(ms * SPEED_ROOM)

    def wearing(at: int) -> bool:
        near = [t for t in tags if t.asset_id == live.asset_id and t.color and abs(t.at_ms - at) <= FULL_TAG_MS]
        return not (color and near) or _same_color(min(near, key=lambda t: abs(t.at_ms - at)).color, color)

    out = []
    for a, b in sorted(runs, key=lambda r: abs((r[0] + r[1]) // 2 - live.in_ms)):
        if len(out) >= want:
            break
        if b - a < room:
            continue
        x = a + (b - a - room) // 2
        if (any(x - APART_MS < y and p < x + room + APART_MS for p, y in taken) or not wearing(x + room // 2)
                or seated(tags, live.asset_id, x + room // 2)):
            continue
        try:
            if _out_of_view(ctx, live.asset_id, x, x + room) or (clear and not clear(live.asset_id, x)):
                continue
        except Exception:  # noqa: BLE001
            continue
        taken.append((x, x + room))
        out.append((ClipRef(asset_id=live.asset_id, in_ms=x, out_ms=x + ms, room_ms=room - ms), "replay_full"))
    return out


def _steps_out(ctx: RunContext, live: Speech, a: int, b: int) -> bool:
    """Does she leave the picture during this beat? Half a second of it shows (absent() alone lets 1.2 s pass)."""
    absent = getattr(ctx.frames, "absent", None)
    try:
        # looked at once for the whole line (match_assets has asked already), then beat by beat
        return bool(absent and any(min(y, live.in_ms + b) - max(x, live.in_ms + a) >= STEPS_OUT_MS
                                   for x, y in absent(live.asset_id, live.in_ms, live.out_ms, STEPS_OUT_MS)))
    except Exception:  # noqa: BLE001
        return False


WORN_TYPES = ("look_full", "look_half")
STYLING_WORDS = ("搭", "配", "穿上", "上身", "穿出来", "穿起来")


def needs_worn(shot) -> bool:
    """A line that has to show the product worn: the storyboard asked for a look or a styling shot, or
    the anchor is talking about wearing it / what to wear it with."""
    return shot.shot_type in (*WORN_TYPES, "detail_match") or any(w in (shot.line or "") for w in STYLING_WORDS)


BROLL_LOOK_MS = 8000
MUTE_CHUNK_MS = 300_000  # silence is measured in stretches this long, once
MUTE_SHARE = 0.45  # of another moment of the replay must be silence for it to play under other words


def broll_window(n: int) -> tuple[int, int, int]:
    """The n-th stretch of a replay as replay_broll looks at it (also asked for ahead of time)."""
    return max(0, n * BROLL_LOOK_MS - 500), (n + 1) * BROLL_LOOK_MS + 500, STEPS_OUT_MS


def _stops_of(ctx: RunContext, asset_id: str, n: int) -> list[tuple[int, int]]:
    key = (id(ctx.asr), asset_id, n)
    if key not in _stops_seen:
        _stops_seen[key] = ctx.asr.stops(asset_id, [(n * MUTE_CHUNK_MS, (n + 1) * MUTE_CHUNK_MS)])
    return _stops_seen[key]


_stops_seen: dict = {}


def replay_broll(ctx: RunContext, tags: list, shot, live: Speech, named: str | None,
                 taken: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pictures from the same replay of the anchor wearing this product, together as long as the shot:
    every 2 s frame tag clear and the same item, no distraction, no colour other than the one the line
    names, not on screen in another shot, and somebody in the picture throughout (frames.absent).

    Full-length moments first, as up to 3 cutaways of at least 2 s: far enough away that her lips
    don't visibly say other words. A full-length pose rarely lasts 7 s (2026-11-28: one window walked
    up to the camera talking, out of sync with the voice). Only when those don't add up, one
    half-length stretch. [] when nothing fits."""
    from ..workers.pilot import _same_color

    grid, need = ctx.limits.frame_every_ms, shot.duration_ms
    absent = getattr(ctx.frames, "absent", None)

    def ok(t, kinds) -> bool:
        return (t.asset_id == live.asset_id and t.shot_type in kinds and t.product_visible == "clear"
                and t.same_item == "yes" and abs(t.at_ms - live.in_ms) <= SAME_OUTFIT_MS and not _distraction(t, ctx.rules.picture_distractions)
                and not (named and t.color and not _same_color(t.color, named)))

    def runs(kinds) -> list[tuple[int, int]]:
        out, cur = [], []
        for t in sorted(tags, key=lambda t: t.at_ms):
            if ok(t, kinds) and cur and t.at_ms - cur[-1].at_ms <= grid:
                cur.append(t)
            else:
                if cur:
                    out.append((max(0, cur[0].at_ms - grid // 2), cur[-1].at_ms + grid // 2))  # a tag stands for 2 s
                cur = [t] if ok(t, kinds) else []
        if cur:
            out.append((max(0, cur[0].at_ms - grid // 2), cur[-1].at_ms + grid // 2))
        return out

    def free(a, b, used) -> bool:
        return not any(a < y and x < b for x, y in used)

    stops = getattr(ctx.asr, "stops", None)

    def mute(a, b) -> bool:
        """She says little here: posing, walking, turning. Elsewhere her mouth would say other words than are heard."""
        if not stops:
            return True
        try:
            silent = [x for k in range(a // MUTE_CHUNK_MS, (b - 1) // MUTE_CHUNK_MS + 1) if any(
                x < b and a < y for x, y in _stops_of(ctx, live.asset_id, k)) for x in _stops_of(ctx, live.asset_id, k)]
            return sum(max(0, min(b, y) - max(a, x)) for x, y in silent) >= MUTE_SHARE * (b - a)
        except Exception:  # noqa: BLE001
            return False

    def clean(a, b) -> bool:
        if not mute(a, b):
            return False
        try:  # looked at in 8 s stretches, kept by the frame worker: many short pieces ask about the same ones
            return absent is None or not any(
                x < b and a < y for s in range(a // BROLL_LOOK_MS, (b - 1) // BROLL_LOOK_MS + 1)
                for x, y in absent(live.asset_id, *broll_window(s)))
        except Exception:  # noqa: BLE001
            return False

    # full-length cutaways, closest to the line first, until the shot is covered: one per moment (two
    # pieces of the same pose would be a jump cut). Each at most a beat long (BEAT_MS, 2026-11-30) while
    # there are enough moments; otherwise as long as they last.
    def cover(cap: bool) -> tuple[list, list, int]:
        pieces, used, left = [], list(taken), need
        for a0, b0 in sorted(runs(("look_full",)), key=lambda r: abs(r[0] - live.in_ms)):
            if len(pieces) == (5 if cap else 3) or left <= 0:
                break
            # never leaving a sliver: 4 s is two pieces of 2 s
            want = left if not cap or left <= BEAT_MS[1] else BEAT_MS[1] if left - BEAT_MS[1] >= 2000 else left // 2
            for a in range(a0, b0, 1000):  # slide past a moment she steps out of the picture
                b = min(b0, a + want)
                if b - a >= (1600 if cap else 2000) and free(a, b, used) and clean(a, b):
                    pieces.append((a, b))
                    used.append((a, b))
                    left -= b - a
                    break
        return pieces, used, left

    pieces, used, left = cover(cap=True)
    if left > 0:
        pieces, used, left = cover(cap=False)
    if 0 < left < 2000 and pieces:  # under 2 s left: the last cutaway runs on, never a 1 s flash
        a, b = pieces[-1]
        for x, y in ((a, b + left), (a - left, b)):
            if x >= 0 and free(x, y, [u for u in used if u != (a, b)]) and clean(x, y):
                pieces[-1], left = (x, y), 0
                break
    if left <= 0 or ctx.rules.finish:  # half-length she is seen talking: her own synced picture then
        return pieces if left <= 0 else []
    # otherwise one stretch of full and half looks, as long as the shot
    options = []
    for a0, b0 in runs(WORN_TYPES):
        for a in range(a0, b0 - need + 1, grid):
            if free(a, a + need, taken):
                options.append((abs(a - live.in_ms), a))
    for _, a in sorted(options)[:6]:
        if clean(a, a + need):
            return [(a, a + need)]
    return []


def _distraction(t, words) -> bool:
    return bool(t.action) and any(d in t.action for d in words)


def listen_to(ctx: RunContext, lines: list[tuple[int, str, tuple[int, int], str]], judge: bool = False) -> dict[int, dict]:
    """{seq: what the listening check says} for (seq, asset, window, line); {} without the check. A check that
    can't run says so for every line (the quality check then refuses the video)."""
    check = getattr(ctx.asr, "check_edges", None)
    if not check or not lines or not ctx.rules.finish:
        return {}
    jobs = [{"asset": asset, "start": w[0], "end": w[1], "line": text, **({"judge": True} if judge else {})}
            for _, asset, w, text in lines]
    try:
        return {seq: r for (seq, *_), r in zip(lines, check(jobs), strict=True)}
    except Exception as e:  # noqa: BLE001
        return {seq: {"start": w[0], "end": w[1], "status": "failed", "note": f"{type(e).__name__}: {e}"[:120]}
                for seq, _, w, _ in lines}


ROOM_MS = 1500  # over the shortest allowed length: tightening the pauses and cleaner cuts take about this much
_uncut_lock = threading.Lock()


def enough_ms(ctx: RunContext, req, tempo: float | None = None) -> float:
    """How much speech, at her own pace, a video needs so that it is long enough once played faster."""
    return req.options.target_ms[0] * ctx.rules.bar.min_length_share * (tempo or ctx.limits.tempo) + ROOM_MS


def most_ms(ctx: RunContext, req) -> float:
    """How much speech, at her own pace, still fits the longest video once played faster (the cut and the judge
    count her own seconds: before 2026-12-02 they were given the finished length, which cut the videos short)."""
    return req.options.target_ms[1] * ctx.limits.tempo


def uncuttable(ctx: RunContext, asset_id: str) -> list[tuple[int, int]]:
    """[(start, end)] of the clauses of this replay a quote can't begin or end on: she runs straight on there, and
    no cut gave clean words (the listening check). Remembered, so that no later video tries it again."""
    return [tuple(x) for x in (ctx.store.get_cached(f"uncut-{content_hash(asset_id)}") or {}).get("spans", [])]


def _remember_uncuttable(ctx: RunContext, plan: Plan, clauses: dict) -> None:
    for s in plan.shots:
        lines = [clauses[i] for i in s.source_line_ids if i in clauses]
        if s.heard not in NOT_CLEAN or not lines:
            continue
        ends = [lines[0]] * ("开头" in s.heard_note) + [lines[-1]] * ("结尾" in s.heard_note) or lines
        with _uncut_lock:
            known = uncuttable(ctx, s.source_asset_id)
            new = {(c.start_ms, c.end_ms) for c in ends} - set(known)
            if new:
                ctx.store.put_cached(f"uncut-{content_hash(s.source_asset_id)}", {"spans": sorted([*known, *new])})


def _anchor_away(ctx: RunContext, assets: dict[int, str], windows: dict[int, tuple[int, int]]) -> dict:
    """{shot seq: stretches with nobody in the picture} for the live shots, checked side by side
    (about 1 s each). A frame worker without the check, or a failed check, leaves the shot as it is."""
    absent = getattr(ctx.frames, "absent", None)
    if not absent or not windows:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    def check(seq):
        try:
            return seq, absent(assets[seq], *windows[seq])
        except Exception:  # noqa: BLE001
            return seq, []

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(check, windows))


def selling_input(ctx: RunContext, req, content: list[tuple[int, str]]) -> SellingInput:
    """卖点匹配's question for these lines. One function, so select_quotes can ask it ahead of time
    (while the lines are being checked) and storyboard finds the answer in the cache."""
    rule_id, order = ctx.rules.priority_for(req.product)
    o = req.options
    cases = [Case(**c) for c in ctx.cases.similar(req.product.category, req.product.price, o.focus, o.hook_style)]
    return SellingInput(product=req.product, content=[ContentItem(seq=n, text=t) for n, t in content],
                        rule_id=rule_id, priority_rule=order, cases=cases, focus=o.focus,
                        max_support=ctx.rules.max_support_points)


def match_assets(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """10. Footage for every shot. Slice: the live picture by default, a product shot over it when the
    live picture doesn't show what is being said (or shows a distraction: the anchor eating …). Material: always from the asset library.
    No candidates → the shot goes on the reshoot list; a failed ranking takes the first candidate."""
    ctx = runtime.context
    req = request(ctx, state)
    plan = load(ctx, state, "plan", Plan)
    tags = load(ctx, state, "frame_tags", FrameTags).tags if state.get("frame_tags") else []
    clauses = {c.i: c for c in load(ctx, state, "clauses", Transcript).lines} if state["mode"] == "slice" else {}
    shots, gaps, entries, flags = [], [], [], []
    ranking: dict[int, tuple[AssetInput, Speech | None]] = {}  # position in `shots` → agent input
    windows = {shot.seq: cut_points(clauses, shot.source_line_ids, ctx.rules, getattr(ctx.asr, "quietest", None),
                                    shot.source_asset_id)
               for shot in plan.shots if shot.source_line_ids and clauses}
    heard = listen_to(ctx, [(s.seq, s.source_asset_id, windows[s.seq], s.line) for s in plan.shots if s.seq in windows])
    if heard:  # cut where the line sounds like its words
        windows, heard = settle(ctx, plan, heard)
        plan = plan.model_copy(update={"shots": [s.model_copy(update={
            "heard": heard[s.seq]["status"], "heard_note": heard[s.seq]["note"], "char_at": heard[s.seq].get("chars") or [],
            "duration_ms": windows[s.seq][1] - windows[s.seq][0]}) if s.seq in heard else s for s in plan.shots]})
        plan = plan.model_copy(update={"shots": [unsaid_out(s) for s in plan.shots]})
        if halves := (load(ctx, state, "proofread", Proofread).halves if state.get("proofread") else {}):
            plan = plan.model_copy(update={"shots": [s.model_copy(update={"heard": "bad", "heard_note": "；".join(
                x for x in (s.heard_note, halves[s.line]) if x)}) if s.line in halves else s for s in plan.shots]})
        _remember_uncuttable(ctx, plan, clauses)
        kept = without_bad(plan, enough_ms(ctx, req))
        flags += [f"edge_dropped:shot{s.seq}:{s.heard_note}" for s in plan.shots if s not in kept.shots]
        plan = kept
        windows = {s.seq: windows[s.seq] for s in plan.shots if s.seq in windows}
        flags += [f"edge_{r['status']}:shot{seq}:{r['note']}" for seq, r in heard.items() if r["status"] != "ok"]
    away = _anchor_away(ctx, {s.seq: s.source_asset_id for s in plan.shots}, windows)
    if ctx.rules.finish:
        plan = plan.model_copy(update={"shots": [with_phrases(ctx, s, windows[s.seq], clauses) if s.seq in windows else s
                                                 for s in plan.shots]})
    shown = [t for t in tags if any(a <= t.at_ms <= b for a, b in windows.values())]
    taken = list(windows.values())  # replay time already on screen (or rejected): never reused as B-roll
    # up to two thirds of the shots (half looked thin: "more footage of the product", 2026-11-28 review)
    closeups_left = (len(plan.shots) * 2 + 2) // 3 if req.options.closeups else 0
    budget_ms = None
    if ctx.limits.phrases and req.options.closeups:
        # Leave room for verified details without letting a new task ID change which words get cutaways.
        budget_ms = (max(FOOTAGE_MIX) * plan.total_ms if ctx.rules.showcase_packaging
                     else footage_budget(req.run_id, plan))
    inserts: list = []  # (asset, start, end) of close-up footage on screen or reserved: no insert repeats it
    footage_used: list = []  # material mode: (asset, start, end) of footage on screen
    try_on_left = TRY_ON_MS if ctx.limits.try_on_opening else 0  # the opening's montage of the product worn
    opening_shots = 0  # lines it covers so far
    for shot in plan.shots:
        live, distracted, shows_product, closeup = None, False, False, []
        if shot.seq in windows:
            start, end = windows[shot.seq]
            live = Speech(kind="live", asset_id=shot.source_asset_id, in_ms=start, out_ms=end)
            seen = [t for t in tags if start <= t.at_ms <= end]
            distracted = any(t.action and any(d in t.action for d in ctx.rules.picture_distractions) for t in seen)
            if away.get(shot.seq):  # the anchor out of the picture (bent down, walked off): footage over it
                distracted = True
                flags += [f"anchor_out_of_frame:shot{shot.seq}:{a}-{b}" for a, b in away[shot.seq]]
            shows_product = bool(seen) and all(t.product_visible != "none" for t in seen) and not distracted
            if shot is plan.shots[-1]:  # the closing shot: the product clearly in view, or footage of it
                shows_product = shows_product and sum(t.product_visible == "clear" for t in seen) * 2 >= len(seen)
            needs_detail = shot.shot_type.startswith("detail") and all(t.shot_type != shot.shot_type for t in seen)
            if try_on_left >= TRY_ON_LEAST_MS and len(shots) == opening_shots:  # the hook over the product worn
                opened = try_on_opening(ctx, req, shot, live, tags, taken, inserts,
                                        worn_color(seen, req.product.colors) or worn_color(shown, req.product.colors),
                                        try_on_left)
                if opened:
                    shots.append(opened[0])
                    opening_shots += 1
                    try_on_left -= opened[2] if opened[2] >= shot.duration_ms else try_on_left
                    flags.append(f"try_on_opening:shot{shot.seq}:" + ",".join(opened[1]))
                    continue
                if not opening_shots:
                    flags.append("try_on_opening:none")  # no footage of it worn: the opening stays on her
                try_on_left = 0
            # a long line: the picture changes every 1-2 s on the words, her voice running on
            # (before a whole-line close-up: one close-up held for 11 s was as rigid as her, 2026-11-30)
            beat = beat_pictures(ctx, req, shot, live, clauses, tags, taken, inserts,
                                 opening=shot is plan.shots[0], show_her=shows_product,
                                 worn=worn_color(seen, req.product.colors) or worn_color(shown, req.product.colors),
                                 sure=worn_color(seen, req.product.colors) is not None,
                                 so_far_ms=sum(s.duration_ms for s in shots), budget_ms=budget_ms)
            if beat:
                shots.append(beat[0])
                flags.append(f"beats:shot{shot.seq}:" + ",".join(beat[1]))
                continue
            if closeups_left and shot is not plan.shots[0] and (
                    budget_ms is None or sum(y - x for _, x, y in inserts) + shot.duration_ms <= budget_ms):  # 商品特写 version: details in close-up
                closeup = closeup_footage(ctx, req.product, shot)
                if closeup:
                    a, r = closeup[0]  # most likely on screen in this shot: not also an insert
                    inserts.append((a, r.start_ms, r.start_ms + shot.duration_ms))
                    closeups_left -= 1
                    flags.append(f"closeup:shot{shot.seq}:{closeup[0][1].shot_type}")
            if shows_product and not needs_detail and not closeup:  # the live picture already shows what is said
                # the opening starts on her: an insert there only after at least 3 s of her (a 5 s hook)
                hook_ok = shot is not plan.shots[0] or shot.duration_ms >= 5000
                inserted = with_insert(ctx, req.product, shot, live, inserts) if closeups_left and hook_ok else None
                if inserted:  # 商品特写 version: a close-up near the end of the line
                    closeups_left -= 1
                    flags.append(f"closeup_insert:shot{shot.seq}:{inserted.cutaways[0].asset_id}")
                    shots.append(inserted)
                else:
                    # a short phrase is one picture: her saying it, and every other one her in the outfit
                    other = (replay_broll(ctx, tags, shot, live, named_color(shot.line or "", req.product.colors) or worn_color(
                        shown, req.product.colors), taken) if ctx.rules.finish and ctx.limits.phrases and shots
                        and len(shots) % 2 and shot is not plan.shots[-1] else [])
                    if len(other) == 1 and getattr(ctx.frames, "face", lambda *_: True)(live.asset_id, sum(other[0]) // 2):
                        taken += other
                        shots.append(shot.model_copy(update={"speech": live, "clip": ClipRef(
                            asset_id=live.asset_id, in_ms=other[0][0], out_ms=other[0][0] + shot.duration_ms)}))
                        flags.append(f"outfit:shot{shot.seq}")
                    else:
                        shots.append(shot.model_copy(update={"clip": _picture(live), "speech": live}))
                continue
        named = named_color(shot.line or shot.caption or "", req.product.colors)
        on = worn_color(shown, req.product.colors)  # never another colour than the one she has on (2026-12-01)
        colors = [named] if named else [on] if on else req.product.colors
        found = closeup or _find(ctx, req.product.name, colors, shot.shot_type, shot.duration_ms, named, shot.line)
        worn = needs_worn(shot)
        if not found and worn:  # footage of someone wearing it, before footage of it lying flat
            found = [f for t in WORN_TYPES for f in _find(ctx, req.product.name, colors, t, shot.duration_ms, named)]
        if not found and worn and live is not None:
            # the anchor wearing it elsewhere in the replay, under her words here (2026-11-28: 「搭靴子…配
            # 瘦一点的裤子」 played over a close-up of the coat lying flat; no worn footage existed)
            pieces = replay_broll(ctx, tags, shot, live, named, taken)
            if pieces:
                taken += pieces
                flags.append(f"replay_broll:shot{shot.seq}:" + ",".join(f"{a}-{b}" for a, b in pieces))
                clips = [ClipRef(asset_id=live.asset_id, in_ms=a, out_ms=b) for a, b in pieces]
                shots.append(shot.model_copy(update={"clip": clips[0], "cutaways": clips[1:], "speech": live}))
                continue
        if named and not found:
            found = _find(ctx, req.product.name, colors, None, shot.duration_ms, named)
        if named and not found and live is not None and not distracted:
            # the line names a colour there is no footage of: the live picture at least shows that colour
            flags.append(f"live_kept_for_color:shot{shot.seq}:{named}")
            shots.append(shot.model_copy(update={"clip": _picture(live), "speech": live}))
            continue
        if not found and live is not None and (shot is plan.shots[-1] or not shows_product):
            # any footage of the product beats a live picture without it: the closing shot, and any
            # shot whose picture shows another item or nothing of it (2026-11-28: a 「这种毛衣」 hook
            # played over the anchor in someone else's coat, because no full-body footage existed)
            found = _find(ctx, req.product.name, colors, None, shot.duration_ms, named)
            if found and shot is not plan.shots[-1]:
                flags.append(f"shot_type_substituted:shot{shot.seq}:{shot.shot_type}->{found[0][1].shot_type}")
        if not found and live is None:
            # material mode has no live picture to fall back on: rather than an empty shot, use the
            # product's other footage and flag it (the reviewer sees it; the reshoot list keeps it)
            found = ctx.library.find(req.product.name, req.product.colors, None, shot.duration_ms)
            if found:
                flags.append(f"shot_type_substituted:shot{shot.seq}:{shot.shot_type}->{found[0][1].shot_type}")
                gaps.append(f"镜头 {shot.seq}：缺 {shot.shot_type} 素材，暂用 {found[0][1].shot_type}")
        if not found:
            shots.append(shot.model_copy(update={"clip": _picture(live), "speech": live or shot.speech}))
            if live is None:
                gaps.append(f"镜头 {shot.seq}：缺 {shot.shot_type} 素材（{shot.duration_ms / 1000:.1f} 秒）")
            continue
        if live is None and state["mode"] == "material":
            pictures = footage_pictures(ctx, req.product.name, shot, colors, named, found, footage_used)
            if pictures:
                cue_at = cue_starts(shot.caption_cues, shot.duration_ms) if len(shot.caption_cues) > 1 else []
                shots.append(shot.model_copy(update={"clip": pictures[0], "cutaways": pictures[1:], "cue_at": cue_at}))
                flags.append(f"footage_beats:shot{shot.seq}:{len(pictures)}")
                continue
        ranking[len(shots)] = (AssetInput(
            seq=shot.seq, line=shot.line, purpose=shot.purpose, shot_type=shot.shot_type, need_ms=shot.duration_ms,
            colors=req.product.colors, candidates=[
                Candidate(index=n, asset_id=a, in_ms=r.start_ms, out_ms=r.end_ms, shot_type=r.shot_type, color=r.color)
                for n, (a, r) in enumerate(found[:8])]), live)
        shots.append(shot)  # placeholder, filled after the ranking below
    # rank all shots that need product footage at once
    inputs = [inp for inp, _ in ranking.values()]
    if ctx.limits.rank_footage_with_model:
        results = AssetAgent().run_many(inputs, ctx.models, ctx.store, ctx.limits.model_concurrency)
    else:  # in the order found; the pass below moves any clip already on screen to the next one
        results = [AgentResult(AssetAgent.output_model(choice=i.candidates[0].index,
                                                       alternates=[c.index for c in i.candidates[1:4]]), [], "code")
                   for i in inputs]
    # each shot is ranked on its own, so several picked the same top clip: 5 of 7 shots of one video
    # showed the same hanger shot (2026-11-28). In order, a clip whose moment is already on screen (a
    # whole shot, an insert, a cutaway) gives way to the shot's next choice, then to any other candidate,
    # then to a later stretch of a candidate; only when nothing is left does it repeat.
    screen = [(c.asset_id, c.in_ms, c.out_ms) for s in shots for c in ([s.clip] if s.clip else []) + s.cutaways]

    def on_screen(c: ClipRef) -> bool:
        return any(a == c.asset_id and c.in_ms < y and x < c.out_ms for a, x, y in screen)

    for (pos, (inp, live)), result in zip(ranking.items(), results, strict=True):
        if isinstance(result, AgentFailed):
            clip, alternates = to_clips(inp, AssetAgent.output_model(choice=0))
            flags.append(f"assets_degraded:shot{inp.seq}:{result}")
        else:
            clip, alternates = to_clips(inp, result.output)
            if result.attempts:  # ranked by the model (not by code)
                entries.append(trace("match_assets", result))
        if on_screen(clip):
            others = alternates + [to_clips(inp, AssetAgent.output_model(choice=x.index))[0] for x in inp.candidates]
            later = [ClipRef(asset_id=c.asset_id, in_ms=c.in_ms + k * 1000, out_ms=c.in_ms + k * 1000 + inp.need_ms)
                     for c in inp.candidates for k in range(1, 20) if c.in_ms + k * 1000 + inp.need_ms <= c.out_ms]
            rest = [c for c in others + later if not on_screen(c)]
            if rest:
                alternates = ([clip] + [c for c in alternates if c != rest[0]])[:3]  # the plan keeps 3
                clip = rest[0]
        screen.append((clip.asset_id, clip.in_ms, clip.out_ms))
        shot = shots[pos]
        shots[pos] = shot.model_copy(update={"clip": clip, "alternates": alternates, "speech": live or shot.speech})
    if state["mode"] == "slice" and ctx.limits.try_on_opening and shots:
        closed = closing_look(ctx, req, shots[-1], tags, taken)
        if closed is not None:
            shots[-1] = closed
            flags.append(f"closing_look:shot{closed.seq}")
    new = plan.model_copy(update={"shots": shots, "gaps": gaps})
    return {"plan": ctx.store.put("plan", new), "trace": entries, "flags": flags}


CLOSE_MS = 2500  # the video ends on her full length in the piece, this long, steady
CLOSE_LEAST_MS = 1400  # or this long, from a 2 s moment of it (SPEED_ROOM)


def closing_look(ctx: RunContext, req, shot, tags: list, taken: list):
    """The closing shot with its last CLOSE_MS (or its whole last picture, when that is shorter) as her standing back
    in the outfit, head to foot, while her last words run on; None when its last picture isn't her talking or the
    replay has no such moment. The editors end 13 of 15 videos on her full length in the piece, steady (docs/EDIT_STUDY.md);
    ours ended on whatever she did at the last word: 寒屿清川 leaning into the lens, half her face cut off (2026-12-04)."""
    live = shot.speech
    if live is None or live.kind != "live" or shot.clip is None:
        return None
    pics = [shot.clip, *shot.cutaways]
    last = pics[-1]
    if last.asset_id != live.asset_id or not live.in_ms - 50 <= last.in_ms <= live.out_ms:
        return None  # footage of the product already closes it
    length = last.out_ms - last.in_ms
    if length < CLOSE_LEAST_MS or (len(pics) == 1 and shot.try_on_ms):
        return None
    full = getattr(ctx.frames, "full_length", None)
    try:
        if full and any(a <= last.out_ms - min(length, CLOSE_MS) and last.out_ms <= b
                        for a, b in full(live.asset_id, last.out_ms - min(length, CLOSE_MS), last.out_ms)):
            return None  # she stands back there already
    except Exception:  # noqa: BLE001
        pass
    # where the picture may change: where a phrase starts (the bar refuses a change inside one; 红蔷迷梦, 2026-12-04),
    # or the last picture's own start; the end shot CLOSE_MS long if it can be, else CLOSE_LEAST_MS
    begins = shot.duration_ms - length
    cues = [c for c in (shot.cue_at if len(shot.cue_at) == len(shot.caption_cues) else [])
            if begins + BEAT_MS[0] <= c <= shot.duration_ms - CLOSE_LEAST_MS]
    splits = sorted({*cues, begins}, key=lambda c: (abs(shot.duration_ms - c - CLOSE_MS), c))
    seen = [t for t in tags if live.in_ms <= t.at_ms <= live.out_ms]
    color = worn_color(seen, req.product.colors)
    for at in splits:
        ms = shot.duration_ms - at
        found = full_length_moments(ctx, live, tags, taken, color, ms, 1)
        if found:
            break
    else:
        return None
    end = found[0][0]
    if ms < length:
        pics = [*pics[:-1], last.model_copy(update={"out_ms": last.out_ms - ms}), end]
    else:
        pics = [*pics[:-1], end]
    return shot.model_copy(update={"clip": pics[0], "cutaways": pics[1:]})


def auto_review(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """11. Rules in code first, then 合规审核 Agent (only judges). The verdict is computed in code."""
    ctx = runtime.context
    req = request(ctx, state)
    plan = load(ctx, state, "plan", Plan)
    found = plan_rule_findings(plan, req.product, ctx.rules)
    if state["mode"] == "slice" and ctx.rules.finish and state.get("phase") != "video":
        # a line that can't be cut clean: another one, rather than a video the quality check refuses (2026-12-01)
        found += [Finding(rule_id="rule.edges", severity="fix", seq=s.seq, fix_at="content",
                          detail=f"{s.heard_note}，剪不干净，换一句") for s in plan.shots if s.heard in NOT_CLEAN]
    if state.get("phase") == "video" and state.get("clauses"):  # a reviewer changed captions
        said = "".join(line.text for line in load(ctx, state, "clauses", Transcript).lines)
        allowed = {w for w in ctx.rules.protected_terms + ctx.rules.claim_terms if w in said}
        allowed |= set(req.product.selling_points) | set(req.product.colors)
        fixed = _proofread(ctx, state)
        for s in plan.shots:
            if s.caption != s.line and s.caption != fixed.get(s.line):  # a reviewer's caption, not 字幕校对's
                for p in caption_edit_problems(s.caption, allowed, req.product, ctx.rules):
                    found.append(_finding("rule.caption_edit", s.seq, p))
    inp = ComplianceInput(product=req.product, plan_version=plan.version, rule_findings=found,
                          shots=[ReviewShot(seq=s.seq, purpose=s.purpose, line=s.line, caption=s.caption)
                                 for s in plan.shots])
    entries, flags = [], []
    # the same lines were already checked when they were picked (select_quotes): reuse that answer
    answer = (reuse(load(ctx, state, "quotes_vetted", VettedQuotes), inp.shots, _proofread(ctx, state))
              if state.get("quotes_vetted") else None)
    if answer is None:
        try:
            result = ComplianceAgent().run_cached(inp, ctx.models, ctx.store)
            answer = result.output
            entries.append(trace("auto_review", result))
        except AgentFailed as e:
            flags.append(f"compliance_model_unavailable:{e}")
    review = verdict(plan.version, found, answer)
    review_id = ctx.store.put("review", review)
    out = {"review": review_id, "trace": entries, "flags": flags}
    if review.verdict == "hard_fail":
        out["status"] = "stopped"
        return out
    if state.get("plan_by") == "human":  # a reviewer's plan goes back to the reviewer as is
        out["best_plan"] = None
        return out

    # Remember the best agent-made version: reworks don't always improve the plan (on the real
    # pilot runs the first rework helped, the second made it worse), so the reviewer gets the
    # best one seen, not simply the last one.
    score = _score(review)
    best = state.get("best_plan")
    if best is None or score < (0,) * (len(score) - len(best["score"])) + tuple(best["score"]):  # older 2-part
        best = {"plan": state["plan"], "review": review_id, "score": list(score)}
        out["best_plan"] = best
    if review.verdict == "revise":
        out["review_round"] = state.get("review_round", 0) + 1
        reworkable = [f for f in review.findings if f.severity == "fix" and not already_tried(f, state)]
        if not reworkable:  # only problems select_quotes already worked on: the best version to the human
            out["flags"] = flags + [f"review_unresolved:plan_v{ctx.store.get(best['plan'], Plan).version}"]
            out["plan"], out["review"] = best["plan"], best["review"]
        elif out["review_round"] > ctx.limits.review_rounds:  # reworks used up: hand over the best version
            # (a discarded later version was never shown to anyone, so no decision can refer to it)
            out["flags"] = flags + [f"review_unresolved:plan_v{ctx.store.get(best['plan'], Plan).version}"]
            out["plan"], out["review"] = best["plan"], best["review"]
    return out


def _score(review: Review) -> tuple[int, int, int]:
    """Lower is better: a version too short to be a video loses to any full-length one, then must-fix problems,
    then other problems to fix. (平川漫叙, 2026-12-09: a 9 s rework with one problem, too short, beat the 40 s
    first version with three, and was handed over.)"""
    fixes = [f for f in review.findings if f.severity in ("block", "fix")]
    return (sum(f.rule_id == "rule.too_short" for f in fixes), sum(f.rule_id in MUST_FIX for f in fixes), len(fixes))


def cut_points(clauses: dict, line_ids: list[int], rules, quietest=None, asset_id: str = "") -> tuple[int, int]:
    """Where to cut a quote: a little before its first word and well after its last, so the anchor
    breathes in and her last syllable rings out (word timestamps end early; cutting exactly on them
    sounded clipped, 2026-11-27 review). Never into the neighbouring clauses' words: at most up to
    a third of the way into the pause between them. With `quietest` (the ASR worker), each cut then
    moves to the quietest 10 ms near it, measured in the audio: where the anchor runs one sentence
    into the next, that is the breath between them, not the onset of the next word."""
    first, last = clauses[line_ids[0]], clauses[line_ids[-1]]
    prev, nxt = clauses.get(line_ids[0] - 1), clauses.get(line_ids[-1] + 1)
    lead = rules.cut_lead_ms if prev is None else min(rules.cut_lead_ms, max(0, first.start_ms - prev.end_ms) // 3)
    tail = rules.cut_tail_ms if nxt is None else min(rules.cut_tail_ms, max(0, nxt.start_ms - last.end_ms) * 2 // 3)
    start, end = max(0, first.start_ms - lead), last.end_ms + tail
    bounds = getattr(getattr(quietest, "__self__", None), "speech_bounds", None)
    if bounds and asset_id:  # the voice's real onset and decay, from the audio (clipflow/audio_cut.py)
        try:
            fw = (first.words or [None])[0]
            lw = (last.words or [None])[-1]
            pw = (prev.words or [None])[-1] if prev else None
            nw = (nxt.words or [None])[0] if nxt else None
            return bounds(asset_id, fw.start_ms if fw else first.start_ms, lw.end_ms if lw else last.end_ms,
                          (pw.end_ms if pw else prev.end_ms) if prev else None,
                          (nw.start_ms if nw else nxt.start_ms) if nxt else None)
        except Exception:  # noqa: BLE001  (no audio to measure: the padded points below)
            pass
    if quietest and asset_id:
        try:
            start = quietest(asset_id, max(0, start - 120), min(first.start_ms + 40, start + 120))
            end = quietest(asset_id, max(last.end_ms - 120, end - 200), end + (120 if nxt is None else 60))
        except Exception:  # noqa: BLE001  (no audio to measure: keep the padded points)
            pass
    return start, max(end, start + 1)


def named_color(line: str, colors: list[str]) -> str | None:
    """The product colour a line names (「我穿的是黑色」→ 黑色), so the picture under it can match."""
    from ..workers.pilot import _same_color

    for c in colors:
        core = c.rstrip("色")
        if core and core in line:
            return c
    for word in ("黑色", "白色", "灰色", "咖色", "蓝色", "绿色", "粉色", "米色", "杏色", "红色"):
        if word in line:
            return next((c for c in colors if _same_color(c, word)), None)
    return None


def worn_color(tags: list, colors: list[str]) -> str | None:
    """The product colour she has on in these frames (most of the clear ones), when the product has several."""
    from collections import Counter

    from ..workers.pilot import _same_color

    if len(colors) < 2:
        return None
    seen = Counter(t.color for t in tags if t.color and t.same_item == "yes")
    if not seen:
        return None
    color, n = seen.most_common(1)[0]
    if n * 2 <= sum(seen.values()):
        return None
    return next((c for c in colors if _same_color(c, color)), None)


def _finding(rule_id: str, seq: int, detail: str) -> Finding:
    return Finding(rule_id=rule_id, severity="fix", seq=seq, detail=detail, fix_at="storyboard")


def _picture(live: Speech | None) -> ClipRef | None:
    return ClipRef(asset_id=live.asset_id, in_ms=live.in_ms, out_ms=live.out_ms) if live else None


def confirm_plan(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """12. Pause for a human to approve, edit or reject the Plan (can be turned off per run).

    The decision must name the plan version it is about; approving is impossible while a must-fix
    finding is open, and waiving the other findings needs a reason (see _human.py).
    Nothing before the pause has side effects, so re-running this node on resume is safe."""
    ctx = runtime.context
    req = request(ctx, state)
    plan = load(ctx, state, "plan", Plan)
    if not req.options.confirm_plan:
        return {"plan_decision": None}
    decision = ask("plan", {"plan": plan.model_dump(mode="json"), "review": state.get("review"),
                            "flags": state.get("flags", [])},
                   version=plan.version, plan=plan, blocking=blocking_issues(ctx, state, plan, "plan"),
                   waivable=waivable_findings(ctx, state, plan))
    out = {"plan_decision": ctx.store.put("decision", decision)}
    if decision.verdict == "reject":
        out["status"] = "rejected"
    elif decision.verdict == "edit":
        out["plan"] = ctx.store.put("plan", apply_edits(plan, decision))
        out["plan_by"] = "human"
        out["review_round"] = 0
    return out


def apply_edits(plan: Plan, decision: Decision) -> Plan:
    """Patch the Plan with a reviewer's edits → a new Plan version. Only the named shots change;
    each shot keeps its own speech, so deleting or reordering never shifts the audio.
    Edits were validated against this plan by _human.ask."""
    shots = {s.seq: s for s in plan.shots}
    order = [s.seq for s in plan.shots]
    for e in decision.edits:
        shot = shots.get(e.seq) if e.seq is not None else None
        if shot is None and e.kind in ("caption", "asset", "cut", "delete"):  # a shot this version no longer has
            continue  # (F-03: _human.ask checks against the plan it showed; an answer to an older one is dropped)
        if e.kind == "caption":
            shots[e.seq] = shot.model_copy(update={"caption": e.value, "cues_by": ""})
        elif e.kind == "asset":
            if isinstance(e.value, int) and not 0 <= e.value < len(shot.alternates):
                continue
            clip = shot.alternates[e.value] if isinstance(e.value, int) else ClipRef.model_validate(e.value)
            shots[e.seq] = shot.model_copy(update={"clip": clip, "cutaways": [], "try_on_ms": 0})  # the reviewer's picture, whole
        elif e.kind == "cut" and shot.clip:
            in_ms, out_ms = int(e.value["in_ms"]), int(e.value["out_ms"])
            if in_ms < 0 or out_ms <= in_ms:  # empty or reversed: model_copy skips the contract's checks
                continue
            clip = shot.clip.model_copy(update={"in_ms": in_ms, "out_ms": out_ms})
            speech = shot.speech
            if speech and speech.kind == "live" and speech.asset_id == clip.asset_id:
                speech = speech.model_copy(update={"in_ms": clip.in_ms, "out_ms": clip.out_ms})
            elif speech and speech.kind == "voice":  # the voice-over is the shot's length: the cut only says
                # where the picture starts (cutting the shot short cut the voice off mid-sentence)
                length = speech.out_ms - speech.in_ms
                clip = clip.model_copy(update={"out_ms": clip.in_ms + length})
            shots[e.seq] = shot.model_copy(update={"clip": clip, "speech": speech, "cutaways": [], "heard": "",
                                                   "duration_ms": clip.out_ms - clip.in_ms})
        elif e.kind == "delete":
            if e.seq in order:
                order.remove(e.seq)
        elif e.kind == "order":
            if sorted(e.value) == sorted(order):  # every shot left, each once, or the edit is ignored
                order = list(e.value)
        # music / cover are render settings: they live on the Timeline, not on a shot
    return plan.model_copy(update={"version": plan.version + 1, "shots": [shots[s] for s in order]})
