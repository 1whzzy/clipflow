"""Nodes 14–18: the shared video stage (Plan → Timeline → MP4 → checks → human review → delivery)."""
from langgraph.runtime import Runtime

from ..agents.captions import fits
from ..contracts import (
    AudioItem, Caption, Decision, Delivery, EndCard, Plan, Product, QCCheck, QCReport, RenderResult, RunRequest,
    Timeline, Transcript, VideoItem,
)
from ..finish import bar_problems, cue_times, cues_from_words, faster, finish, said
from ..graph.context import RunContext
from ..graph.state import RunState
from ._human import ask, blocking_issues, waivable_findings
from ._util import load, request
from .plan import apply_edits

END_CARD_MS = 3000  # how long the end card is on screen: over the last shot, while the anchor still speaks
END_HOLD_MS = 800  # then a short still at the very end (a 3 s silent freeze made viewers swipe away)
MISSING = "placeholder:missing"
# Worn below the waist: the product fills the lower half of almost every frame, so captions go on top.
LOWER_BODY = ("裤", "裙", "鞋", "袜", "靴")


def caption_position(shot_type: str, category: str) -> str:
    if any(k in (category or "") for k in LOWER_BODY):
        return "top"
    return "top" if shot_type in ("look_full", "detail_fit") else "bottom"


def video_caption_position(plan: Plan, category: str) -> str:
    """One place for every caption of a video: jumping between top and bottom from shot to shot looked
    unpolished (2026-11-28 review). The position most shots would want; a tie goes to the top, which
    in a live room is ceiling, not product."""
    wanted = [caption_position(s.shot_type, category) for s in plan.shots]
    return "bottom" if wanted.count("bottom") > wanted.count("top") else "top"


def split_caption(text: str, duration_ms: int, max_chars: int, given: list[str] | None = None
                  ) -> list[tuple[str, int, int]]:
    """One spoken line → on-screen captions of at most `max_chars`, each shown for a share of the shot
    proportional to its length. `given`: where 字幕校对 said to break it, used while those pieces still
    spell the caption (a reviewer may have edited it since); otherwise split at punctuation where
    possible and into even parts where not."""
    import re

    from ..agents.captions import fits

    pieces = [p for p in re.split(r"(?<=[，,。！？!?；;])", text) if p.strip("，,。 ")]
    cues: list[str] = []
    if given and fits(given, text, max_chars):
        pieces, cues = [], [c.strip().rstrip("，,。") for c in given]
    for p in pieces or ([] if cues else [text]):
        p = p.strip().rstrip("，,。")
        if len(p) > max_chars:  # into even parts, never 16 characters plus a lone 「裤子」
            n = -(-len(p) // max_chars)
            size = -(-len(p) // n)
            parts = [p[k:k + size] for k in range(0, len(p), size)]
            cues += parts[:-1]
            p = parts[-1]
        if p:
            if cues and len(cues[-1]) + len(p) <= max_chars // 2:  # glue very short bits to the previous cue
                cues[-1] += p
            else:
                cues.append(p)
    total = sum(len(c) for c in cues) or 1
    out, at = [], 0
    for n, c in enumerate(cues):
        end = duration_ms if n == len(cues) - 1 else at + duration_ms * len(c) // total
        out.append((c, at, end))
        at = end
    return out


def fix_caption(text: str, fixes: dict[str, str]) -> str:
    for wrong, right in fixes.items():
        text = text.replace(wrong, right)
    return text


def make_timeline(plan: Plan, req: RunRequest, version: int, cue_chars: int = 16,
                  caption_fixes: dict[str, str] | None = None, end_card: bool = True,
                  fade_out_ms: int = 0, words: dict[int, list] | None = None) -> Timeline:
    """Pure function: same Plan + settings → same Timeline. Only code writes timelines.
    Each shot brings its own picture and its own speech, so edits can't misalign them.
    `words`: {shot seq: [(word, start, end) from the start of its speech]}, to time the captions by."""
    video, audio, captions, at = [], [], [], 0
    position = video_caption_position(plan, req.product.category)
    for shot in plan.shots:
        for k, (clip, off, length) in enumerate(_pictures(shot)):  # one picture, or a few cutaways
            last = off + length == shot.duration_ms
            video.append(VideoItem(shot_seq=shot.seq, asset_id=clip.asset_id if clip else MISSING,
                                   in_ms=clip.in_ms if clip else 0, out_ms=(clip.in_ms if clip else 0) + length,
                                   at_ms=at + off, room_ms=clip.room_ms if clip else 0, montage=off < shot.try_on_ms))
            if shot.speech:  # live: the anchor, even under a product shot; voice: TTS (material mode)
                s = shot.speech
                start = s.in_ms + off
                if start < s.out_ms:
                    audio.append(AudioItem(kind=s.kind, asset_id=s.asset_id, in_ms=start,
                                           out_ms=min(s.out_ms, start + length), at_ms=at + off,
                                           fade_in=k == 0, fade_out=last))
        cues = split_caption(fix_caption(shot.caption, caption_fixes or {}), shot.duration_ms, cue_chars,
                             shot.caption_cues)
        if shot.cue_at and len(shot.cue_at) == len(shot.caption_cues) and fits(shot.caption_cues, shot.caption, 99):
            ends = [*shot.cue_at[1:], shot.duration_ms]
            cues = [(fix_caption(t, caption_fixes or {}), a, b)
                    for t, a, b in zip(shot.caption_cues, shot.cue_at, ends, strict=True) if b > a]
        elif words and words.get(shot.seq):
            mine = words[shot.seq]
            if not shot.caption_cues and said("".join(w for w, _, _ in mine)) == said(shot.caption):
                cues = [(c, 0, 0) for c in cues_from_words(mine, cue_chars)] or cues
            cues = cue_times([t for t, _, _ in cues], words[shot.seq], shot.duration_ms) or cues
        captions += [Caption(start_ms=at + a, end_ms=at + b, text=t, position=position) for t, a, b in cues]
        at += shot.duration_ms
    return Timeline(run_id=plan.run_id, plan_version=plan.version, version=version, video=video, audio=audio,
                    captions=captions, fade_out_ms=min(fade_out_ms, at // 4),
                    end_card=EndCard(start_ms=max(0, at + END_HOLD_MS - END_CARD_MS), end_ms=at + END_HOLD_MS,
                                     lines=end_card_lines(req.product, req.options.cta)) if end_card else None)


def _pictures(shot) -> list[tuple]:
    """(clip, offset in the shot, length) for each picture of a shot: its clip, then its cutaways, each
    for as long as it lasts; the last one runs to the end of the shot."""
    clips = [shot.clip, *shot.cutaways] if shot.clip and shot.cutaways else [shot.clip]
    out, off = [], 0
    for n, clip in enumerate(clips):
        left = shot.duration_ms - off
        length = left if n == len(clips) - 1 else min(left, clip.out_ms - clip.in_ms)
        if length <= 0:
            break
        out.append((clip, off, length))
        off += length
    if off < shot.duration_ms:  # the cutaways ran short: the last picture holds to the end
        clip, start, _ = out[-1]
        out[-1] = (clip, start, shot.duration_ms - start)
    return out


def end_card_lines(product: Product, cta: str) -> list[str]:
    lines = [product.name, " · ".join(product.colors)]
    if product.price is not None and product.price_verified:  # never show an unconfirmed price
        lines.append(f"¥{product.price:g}")
    if cta:
        lines.append(cta)
    return [line for line in lines if line]


def build_timeline(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """14. Plan → Timeline (tracks, in/out points, captions, end card). Code only."""
    ctx = runtime.context
    req = request(ctx, state)
    plan = load(ctx, state, "plan", Plan)
    version = load(ctx, state, "timeline", Timeline).version + 1 if state.get("timeline") else 1
    words = _words(load(ctx, state, "clauses", Transcript), plan) if state.get("clauses") else None
    tl = make_timeline(plan, req, version, ctx.rules.caption_cue_chars, ctx.rules.caption_fixes, ctx.rules.end_card,
                       ctx.rules.fade_out_ms, words if ctx.rules.finish else None)
    if ctx.rules.finish:  # the house style: the same for every product
        position = finished_caption_position(req.product.category)
        tl = tl.model_copy(update={"captions": [c.model_copy(update={"position": position}) for c in tl.captions]})
        tl = finish(tl, req.product, _pauses(ctx), getattr(ctx.frames, "face", None),
                    title=plan.title, accent=plan.title_accent, look=plan.title_look,
                    chars=_characters(plan), details=_detail_finder(ctx, req.product))
        if plan.mode == "slice":
            tl = faster(tl, ctx.limits.tempo)
    return {"timeline": ctx.store.put("timeline", tl)}


def _detail_finder(ctx: RunContext, product):
    """[(asset, ms, word, line)] → [where that detail is in the frame, or None], from a vision model; None when the
    frames can't be read here (no zoom frames then)."""
    still = getattr(ctx.frames, "still", None)
    if still is None:
        return None

    def find(asks):
        from ..agents import AgentFailed
        from ..agents.detail import DetailAgent, DetailInput

        inputs, where = [], []
        for asset, ms, word, line in asks:
            try:
                path = still(asset, ms)
            except Exception:  # noqa: BLE001  an unreadable frame: no frame there
                where.append(None)
                continue
            where.append(len(inputs))
            inputs.append(DetailInput(product=product.name, category=product.category, detail=word, line=line,
                                      path=path))
        results = DetailAgent().run_many(inputs, ctx.models, ctx.store, max_workers=4)
        return [None if k is None or isinstance(results[k], AgentFailed) or not results[k].output.found
                else tuple(results[k].output.box) for k in where]

    return find


def _characters(plan: Plan) -> dict:
    """{(asset, start, end) of a line: [(when a character is said, whether a phrase starts with it)]}, for the lines
    whose characters' times are known from listening."""
    out = {}
    for s in plan.shots:
        if s.speech is None or not s.char_at or len(s.char_at) != sum(len(said(c)) for c in s.caption_cues):
            continue
        first, n = set(), 0
        for c in s.caption_cues:
            first.add(n)
            n += len(said(c))
        out[s.speech.asset_id, s.speech.in_ms, s.speech.out_ms] = [(at, k in first) for k, at in enumerate(s.char_at)]
    return out


def spoken_lines(timeline: Timeline) -> list[tuple[int, int, str]]:
    """(start, end, words on screen) of each line of the finished video."""
    starts = sorted(a.at_ms for a in timeline.audio if a.kind == "live" and a.fade_in)
    end = max((a.at_ms + (a.out_ms - a.in_ms) / timeline.tempo for a in timeline.audio if a.kind == "live"), default=0)
    out = []
    for a, b in zip(starts, [*starts[1:], end]):  # noqa: B905
        text = "".join(c.text for c in timeline.captions if a - 60 <= c.start_ms < b - 60)
        if text and b - a > 300:
            out.append((a, int(b), text))
    return out


def _pauses(ctx: RunContext):
    """Her pauses inside a line: real silences in the sound (clipflow/edges.py), else the voice model's gaps."""
    stops = getattr(ctx.asr, "stops", None)
    if stops is None:
        return getattr(ctx.asr, "inner_pauses", None)

    def pauses(asset: str, start: int, end: int) -> list[tuple[int, int]]:
        return [(a, b) for a, b in stops(asset, [(max(0, start - 400), end + 400)]) if a > start and b < end]

    return pauses


def _without_lines(ctx: RunContext, req: RunRequest, plan: Plan, lines: list, wrong: list[int]) -> Plan | None:
    """The plan without these lines (by number); None when one of them is the opening or the ending, or too little
    would be left."""
    from .plan import ROOM_MS, enough_ms

    if len(lines) != len(plan.shots) or any(k in (0, len(lines) - 1) for k in wrong):
        return None
    kept = [s for k, s in enumerate(plan.shots) if k not in wrong]
    if sum(s.duration_ms for s in kept) < enough_ms(ctx, req) - ROOM_MS:
        return None
    return plan.model_copy(update={"shots": kept})


def finished_caption_position(category: str) -> str:
    """Low on the picture, as in the approved edit; on top for what is worn below the waist."""
    return "top" if any(k in (category or "") for k in LOWER_BODY) else "bottom"


def _words(clauses: Transcript, plan: Plan) -> dict[int, list]:
    by_i = {c.i: c for c in clauses.lines}
    out = {}
    for s in plan.shots:
        lines = [by_i[i] for i in s.source_line_ids if i in by_i]
        if s.speech and s.speech.kind == "live" and lines and all(c.words for c in lines):
            out[s.seq] = [(w.w, w.start_ms - s.speech.in_ms, w.end_ms - s.speech.in_ms) for c in lines for w in c.words]
    return out


def render(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """15. Timeline → MP4 (ffmpeg worker). Re-renders reuse unchanged shots."""
    ctx = runtime.context
    timeline = load(ctx, state, "timeline", Timeline)
    previous = load(ctx, state, "render", RenderResult) if state.get("render") else None
    return {"render": ctx.store.put("render", ctx.renderer.render(timeline, previous))}


def qc(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """16. Measure the MP4 against the output spec (1080x1920, 30 fps, −14 LUFS, length on target).

    Every failed check says who can fix it (system / human / admin); routing.after_qc acts on that.
    A technical failure that survives the automatic retries ends the run as `failed`."""
    ctx = runtime.context
    req = request(ctx, state)
    timeline = load(ctx, state, "timeline", Timeline)
    result = load(ctx, state, "render", RenderResult)
    m = ctx.renderer.measure(result.path)
    c = timeline.canvas
    checks = []
    if (m.width, m.height) != (c.width, c.height):
        checks.append(QCCheck(id="qc.size", severity="fail", detail=f"{m.width}x{m.height}", fix_by="system"))
    if abs(m.fps - c.fps) > 0.01:
        checks.append(QCCheck(id="qc.fps", severity="fail", detail=f"{m.fps} fps", fix_by="system"))
    if m.lufs is not None and abs(m.lufs - c.lufs) > 1.0:
        checks.append(QCCheck(id="qc.loudness", severity="fail", detail=f"{m.lufs} LUFS", fix_by="system"))
    if abs(m.duration_ms - timeline.duration_ms) > 200:
        checks.append(QCCheck(id="qc.sync", severity="fail", detail="rendered length differs from the timeline"))
    if timeline.finished:  # the quality bar: a video that falls short can't be approved
        if m.peak_db is not None and m.peak_db > ctx.rules.bar.max_peak_db:
            checks.append(QCCheck(id="qc.peak", severity="fail", detail=f"peak {m.peak_db} dB", fix_by="system"))
        checks += [QCCheck(id=f"qc.{k}", severity="fail", at_ms=at, detail=d, fix_by="human")
                   for k, at, d in bar_problems(timeline, ctx.rules.bar)]
        plan = load(ctx, state, "plan", Plan)
        if plan.mode == "slice" and not plan.polished:
            checks.append(QCCheck(id="qc.narration", severity="fail", fix_by="human",
                                  detail="旁白没有经过打磨，或回放里看不到这件商品：换回放或重跑一次"))
        checks += [QCCheck(id="qc.edges", severity="fail", fix_by="human",
                           detail=f"镜头 {s.seq}：{s.heard_note}" if s.heard != "failed"
                           else f"镜头 {s.seq} 没能试听核对（{s.heard_note}）：重跑一次")
                   for s in plan.shots if s.heard in ("bad", "failed", "unsure")]
        dropped: dict = {}
        first, clear = timeline.video[0], getattr(ctx.frames, "clear", None)
        if plan.mode == "slice" and first.live and clear and not clear(first.asset_id, first.in_ms):
            checks.append(QCCheck(id="qc.opening_picture", severity="fail", at_ms=0, fix_by="human",
                                  detail="开场画面是糊的（晃动或压缩马赛克）：换一句开场"))
        listen = getattr(ctx.asr, "check_final", None)
        if plan.mode == "slice" and listen:  # the finished sound, not the plan of it: nothing lost, nothing extra
            lines = spoken_lines(timeline)
            try:
                found = listen(result.path, lines)
                wrong = [k for k, r in enumerate(found) if r["status"] != "ok"]
                # a middle line that came out wrong: the video without it, when that is long enough
                better = _without_lines(ctx, req, plan, lines, wrong) if wrong else None
                if better is not None and state.get("qc_round", 0) < ctx.limits.qc_rounds:
                    dropped = {"plan": ctx.store.put("plan", better), "flags": [f"line_dropped_after_listening:{k + 1}" for k in wrong]}
                checks += [QCCheck(id="qc.heard", severity="fail", at_ms=lines[k][0], fix_by="system" if dropped else "human",
                                   detail=f"{lines[k][0] / 1000:.1f} 秒「{lines[k][2][:10]}…」：{found[k]['note'] or '听到的和字幕对不上'}")
                           for k in wrong]
            except Exception as e:  # noqa: BLE001
                checks.append(QCCheck(id="qc.heard", severity="fail", fix_by="human",
                                      detail=f"成片没能试听（{type(e).__name__}）：重跑一次"))
        checks += [QCCheck(id="qc.narration", severity="fail", fix_by="human", detail=f.partition(":")[2])
                   for f in dict.fromkeys(state.get("flags", [])) if f.startswith(("narration:", "narration_unreviewed:"))]
        checks += [QCCheck(id="qc.caption_breaks", severity="fail", fix_by="human",
                           detail=f"镜头 {s.seq} 的字幕没有按意思分段（字幕校对不可用）：重跑一次")
                   for s in plan.shots if s.cues_by == "code" and len(s.caption_cues) > 1]
        checks += [QCCheck(id="qc.frozen", severity="fail", at_ms=at, fix_by="human",
                           detail=f"{at / 1000:.1f} 秒处画面静止或黑屏") for at in m.frozen_ms]
    missing = [v.shot_seq for v in timeline.video if v.asset_id == MISSING]
    if missing:
        checks.append(QCCheck(id="qc.missing_footage", severity="fail", fix_by="human",
                              detail=f"镜头 {missing} 没有画面，请选素材或删除"))
    lo, hi = req.options.target_ms
    video_end = max(v.at_ms + (v.out_ms - v.in_ms) for v in timeline.video)
    if not lo <= m.duration_ms - (timeline.duration_ms - video_end) <= hi:  # without the still at the end
        short = timeline.finished and m.duration_ms < lo * ctx.rules.bar.min_length_share
        checks.append(QCCheck(id="qc.duration", severity="fail" if short else "warn", fix_by="human",
                              detail=f"{m.duration_ms / 1000:.1f} s"))
    report = QCReport(run_id=req.run_id, timeline_version=timeline.version, measured=m, checks=checks,
                      passed=not any(x.severity == "fail" for x in checks))
    out = {"qc": ctx.store.put("qc", report), **(dropped if timeline.finished else {})}
    if not report.passed:
        out["qc_round"] = state.get("qc_round", 0) + 1
        system_left = out["qc_round"] <= ctx.limits.qc_rounds
        stuck = [x for x in checks if x.severity == "fail"
                 and (x.fix_by == "admin" or (x.fix_by == "system" and not system_left))]
        if stuck:
            out["status"] = "failed"
            out["flags"] = [f"qc_failed:{x.id}:{x.detail}" for x in stuck]
    return out


def review_video(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """17. The mandatory human review. Approval is impossible while a must-fix finding or a failed
    QC check is open; waiving other findings needs a reason. Edits patch the Plan; text edits are
    re-checked by auto_review before re-rendering. At most `limits.video_rounds` edit rounds."""
    ctx = runtime.context
    plan = load(ctx, state, "plan", Plan)
    timeline = load(ctx, state, "timeline", Timeline)
    rounds_left = ctx.limits.video_rounds - state.get("video_round", 0)
    decision = ask("video", {"video": load(ctx, state, "render", RenderResult).path, "qc": state.get("qc"),
                             "flags": state.get("flags", []), "rounds_left": rounds_left},
                   version=timeline.version, plan=plan, blocking=blocking_issues(ctx, state, plan, "video"),
                   waivable=waivable_findings(ctx, state, plan), allow_edit=rounds_left > 0)
    out = {"video_decision": ctx.store.put("decision", decision)}
    if decision.verdict == "reject":
        out["status"] = "rejected"
    elif decision.verdict == "edit":
        out["plan"] = ctx.store.put("plan", apply_edits(plan, decision))
        out["plan_by"] = "human"
        out["video_round"] = state.get("video_round", 0) + 1
        out["phase"] = "video"
        out["review_round"] = 0
    return out


def deliver(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """18. Package the approved video. Re-checks the gate as a last line of defence: a video with an
    open must-fix problem is never delivered. Publishing stays manual (out of scope)."""
    ctx = runtime.context
    req = request(ctx, state)
    plan = load(ctx, state, "plan", Plan)
    if blocking := blocking_issues(ctx, state, plan, "video"):
        return {"status": "stopped", "flags": [f"delivery_blocked:{b}" for b in blocking]}
    decision = load(ctx, state, "video_decision", Decision)
    result = load(ctx, state, "render", RenderResult)
    timeline = load(ctx, state, "timeline", Timeline)
    report = load(ctx, state, "qc", QCReport)
    waived = [f"{w}（理由：{decision.reason}）" for w in waivable_findings(ctx, state, plan)]
    delivery = Delivery(run_id=req.run_id, video_path=result.path, plan_version=timeline.plan_version,
                        timeline_version=timeline.version, qc_passed=report.passed, waived=waived)
    return {"delivery": ctx.store.put("delivery", delivery), "status": "done"}
