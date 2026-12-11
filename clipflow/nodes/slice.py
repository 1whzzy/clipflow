"""Nodes 3–7: the slice-mode front (replay → the anchor's best lines). Run as the `slice_front` subgraph."""
import re
import threading
import time
from typing import NamedTuple
from concurrent.futures import ThreadPoolExecutor

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ..agents import AgentFailed, CaptionAgent, ComplianceAgent, LocateAgent, SelectQuotesAgent, VisionAgent
from ..agents.captions import CaptionInput, CaptionLine, Proofread, proofread
from ..agents.polish import AROUND, WEAK_HOOK, Context, PolishAgent, PolishInput, QuoteContext, polished
from ..agents.breaks import BreakLine, BreaksAgent, BreaksInput
from ..agents.judge import Clause, FinalLine, JudgeAgent, JudgeInput, ReviewAgent, ReviewInput, Version, VersionLine
from ..agents.titles import NumberedTitle, TitleAgent, TitleInput, TitleJudgeAgent, TitleJudgeInput, TitleLine
from ..agents.titles import chosen as chosen_title
from ..agents.cut import CutAgent, CutInput, Ending, Phrase, dangling_end
from ..library.owner import own_rows
from .take import CHATTY, arrange, as_quotes, bad_ending, fit, names_it, opens, refine, sentences, takes
from ..agents.compliance import ReviewShot, quote_input, vetted
from ..agents.locate import LocateInput, to_blocks
from ..agents.script import QuoteRules, RefHook, SelectInput, quote_ms, to_quotes
from ..agents.vision import VisionInput, to_frame_tags
from ..contracts import Block, FrameTags, Line, ProductBlocks, Quote, QuoteList, TimeRange, Transcript
from ..contracts.request import parse_ms
from ..edges import clean_clauses, phrases, plain
from ..graph.context import RunContext
from ..graph.state import RunState
from ..storage.artifacts import content_hash
from ._util import load, request, rework_notes, trace, warning_flags
from .plan import NOT_CLEAN, cut_points, enough_ms, listen_to, most_ms, prefetch_plan, uncuttable


def transcribe(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """3. Replay → timestamped transcript (GPU worker, cached by file + range)."""
    ctx = runtime.context
    videos = request(ctx, state).source_videos  # one replay at a time; `look` asks for the next when this falls short
    src = videos[min(state.get("replay_n") or 0, len(videos) - 1)]
    window = TimeRange(start_ms=src.start_ms, end_ms=src.end_ms) if src.start_ms is not None and src.end_ms else None
    return {"transcript": ctx.store.put("transcript", ctx.asr.transcribe(src.asset_id, window))}


def locate_product(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """4. 商品定位 Agent. Not found → pause and ask the user for a rough time range.

    The agent call comes before the pause, which is safe because it is cached: on resume the
    node re-runs from the top and gets the same answer without a model call."""
    ctx = runtime.context
    req = request(ctx, state)
    transcript = load(ctx, state, "transcript", Transcript)
    linked = ctx.library.linked_blocks(req.product.name, transcript.asset_id)
    if linked and linked.blocks:  # ingestion already attributed this replay and a person confirmed it
        return {"blocks": ctx.store.put("blocks", linked), "status": "running", "flags": ["blocks_from_ingestion"]}
    hint = state.get("time_hint")
    window = TimeRange(**hint) if hint else None
    lines = [ln for ln in transcript.lines
             if window is None or (ln.end_ms > window.start_ms and ln.start_ms < window.end_ms)]
    entries, flags, found = [], [], []
    # an hour of replay is ~1,800 lines: ask in chunks (each cached on its own), then merge
    inputs = [LocateInput(product=req.product, asset_id=transcript.asset_id, window=window, lines=chunk)
              for chunk in chunks(lines, ctx.limits.locate_lines_per_call, ctx.limits.locate_overlap_lines)]
    results = LocateAgent().run_many(inputs, ctx.models, ctx.store, ctx.limits.model_concurrency)
    for inp, result in zip(inputs, results, strict=True):
        if isinstance(result, AgentFailed):
            flags.append(f"locate_failed:lines{inp.lines[0].i}-{inp.lines[-1].i}:{result}")
            continue
        found += [b for b in to_blocks(inp, result.output).blocks if b.confidence != "low"]
        entries.append(trace("locate_product", result))
    blocks = ProductBlocks(asset_id=transcript.asset_id, product=req.product.name, blocks=_merge(found))
    if blocks.blocks:
        return {"blocks": ctx.store.put("blocks", blocks), "status": "running", "trace": entries, "flags": flags}

    answer = interrupt({"kind": "needs_input", "node": "locate_product",
                        "question": f"在回放里没找到「{req.product.name}」的讲解，请给出大致时段，或取消。",
                        "expects": {"start": "如 1:02:30 或毫秒", "end": "如 1:10:00 或毫秒"},
                        "or": {"action": "cancel"}})
    if answer.get("action") == "cancel":
        return {"blocks": None, "status": "cancelled", "trace": entries, "flags": flags}
    start = parse_ms(answer.get("start", answer.get("start_ms")))
    end = parse_ms(answer.get("end", answer.get("end_ms")))
    return {"blocks": None, "time_hint": {"start_ms": start, "end_ms": end},
            "status": "running", "trace": entries, "flags": flags}


def chunks(lines: list, size: int, overlap: int) -> list[list]:
    """Consecutive chunks of `size` lines, each sharing `overlap` lines with the one before, so a
    product talked about across a chunk boundary is seen whole in at least one chunk. Blocks found
    twice in the overlap are joined by `_merge`."""
    if len(lines) <= size:
        return [lines] if lines else []
    step = max(1, size - overlap)
    out = [lines[i:i + size] for i in range(0, len(lines) - overlap, step)]
    return [c for c in out if c]


def _merge(blocks: list[Block], gap_ms: int = 5000) -> list[Block]:
    """Join blocks that touch or nearly touch (one stretch of selling split across two chunks)."""
    out: list[Block] = []
    for b in sorted(blocks, key=lambda b: b.start_ms):
        if out and b.start_ms <= out[-1].end_ms + gap_ms:
            last = out[-1]
            conf = "high" if "high" in (last.confidence, b.confidence) else "medium"
            out[-1] = last.model_copy(update={"end_ms": max(last.end_ms, b.end_ms), "confidence": conf,
                                              "evidence": list(dict.fromkeys(last.evidence + b.evidence)),
                                              "line_ids": sorted(set(last.line_ids + b.line_ids))})
        else:
            out.append(b)
    return out


def refine_words(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """5. Re-transcribe only the product blocks with word timestamps → clauses (exact cut points)."""
    ctx = runtime.context
    blocks = load(ctx, state, "blocks", ProductBlocks)
    ranges = [TimeRange(start_ms=b.start_ms, end_ms=b.end_ms) for b in blocks.blocks]
    clauses = ctx.asr.clauses(blocks.asset_id, ranges)
    # the recognizer fills silence and music with subtitle credits it was trained on; nobody said them
    clauses = clauses.model_copy(update={"lines": [c for c in clauses.lines
                                                   if not invented(c, ctx.rules.invented_lines)]})
    if clauses.lines:
        if ctx.limits.phrases and ctx.rules.finish and (silent := _silences(ctx, clauses)):
            clauses = clauses.model_copy(update={"lines": phrases(clauses.lines, silent)})
        return {"clauses": ctx.store.put("clauses", clauses)}
    # Word timestamps came back empty (an ASR hiccup on these ranges): use the line-level transcript
    # inside the blocks. Cuts are less exact, but the run goes on, flagged, instead of feeding the
    # quote agent nothing.
    transcript = load(ctx, state, "transcript", Transcript)
    inside = [ln for ln in transcript.lines if any(r.start_ms <= ln.start_ms < r.end_ms for r in ranges)]
    fallback = Transcript(asset_id=blocks.asset_id, model=f"{transcript.model} (lines, no word timestamps)",
                          lines=inside)
    return {"clauses": ctx.store.put("clauses", fallback), "flags": ["no_word_timestamps:using_line_transcript"]}


BLOCK_EDGE_MS = 500  # words this close to a block's edge belong to it (as ingest.EDGE_MS)


def in_blocks(start_ms: int, end_ms: int, blocks: list) -> bool:
    """Are these words inside one of the blocks?"""
    return any(b.start_ms - BLOCK_EDGE_MS <= start_ms and end_ms <= b.end_ms + BLOCK_EDGE_MS for b in blocks)


def invented(line, phrases: list[str]) -> bool:
    """A known made-up credit, or words stretched far thinner than anybody speaks (under 1.5 a second)."""
    ms = line.end_ms - line.start_ms
    return any(p in line.text for p in phrases) or (ms > 5000 and len(line.text.strip()) * 1000 < 1.5 * ms)


def look(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """6. 画面理解 Agent over frames inside the blocks; drops blocks that mostly show another item.
    If the vision model is unavailable the run continues without picture checks, flagged."""
    ctx = runtime.context
    req = request(ctx, state)
    blocks = load(ctx, state, "blocks", ProductBlocks)
    refs = ctx.library.reference_images(req.product.name)
    tags, entries, flags = [], [], []
    step = ctx.limits.frames_per_call
    # Block by block, in the same batches as ingestion tags each filed stretch (ingest.judge_pictures):
    # the questions are then identical and a filed replay's frames come from the cache, not the
    # vision model (36 calls, 83 s on a 15-stretch replay when they were asked all in one go).
    inputs = []
    for b in blocks.blocks:
        frames = ctx.frames.sample(blocks.asset_id, [TimeRange(start_ms=b.start_ms, end_ms=b.end_ms)],
                                   ctx.limits.frame_every_ms)
        inputs += [VisionInput(product=req.product.name, category=req.product.category, colors=req.product.colors,
                               frames=frames[i:i + step], reference_paths=refs) for i in range(0, len(frames), step)]
    if not inputs:  # nothing to look at: picture checks are skipped, and the reviewer is told so
        flags.append("no_frames:picture_checks_skipped")
    results = VisionAgent().run_many(inputs, ctx.models, ctx.store, ctx.limits.model_concurrency)
    for inp, result in zip(inputs, results, strict=True):
        if isinstance(result, AgentFailed):  # those frames stay untagged; the run goes on, flagged
            flags.append(f"vision_degraded:{inp.frames[0].at_ms}-{inp.frames[-1].at_ms}:{result}")
            continue
        tags += to_frame_tags(inp, result.output).tags
        entries.append(trace("look", result))
    frame_tags = FrameTags(product=req.product.name, tags=tags)

    kept = []
    for b in blocks.blocks:
        inside = [t for t in tags if b.start_ms <= t.at_ms <= b.end_ms]
        other = sum(t.same_item == "no" for t in inside)
        if inside and other > len(inside) / 2:
            flags.append(f"block_dropped:{b.start_ms}-{b.end_ms}:other_item")
        else:
            kept.append(b)
    out = {"frame_tags": ctx.store.put("frame_tags", frame_tags), "trace": entries, "flags": flags}
    if len(kept) != len(blocks.blocks):
        out["blocks"] = ctx.store.put("blocks", blocks.model_copy(update={"blocks": kept}))
        if kept and state.get("clauses"):  # the words of a dropped block go with it: they are about the other item. They were
            # transcribed before this look and stayed, and 亦安时予's video was her talk about another knit (2026-12-04)
            clauses = load(ctx, state, "clauses", Transcript)
            out["clauses"] = ctx.store.put("clauses", clauses.model_copy(update={"lines": [
                c for c in clauses.lines if in_blocks(c.start_ms, c.end_ms, kept)]}))
    # Too little of this replay is the product (often another item filed under its name): the next linked
    # replay, rather than a video that can't reach the bar. Never after a person named the stretch.
    n, short = state.get("replay_n") or 0, sum(b.end_ms - b.start_ms for b in kept) < ctx.limits.min_product_ms
    if short and not state.get("time_hint") and n + 1 >= len(req.source_videos) and ctx.rules.finish:
        # every replay linked to it mostly shows other items: stop before the narration's paid calls. 2026-12-03,
        # 浪漫琦梦 (a blue knit): its filed stretches show her in pink and green sweaters; going on with the last
        # replay made a 5.5 s video after ~10 model calls.
        raise NoProductFootage(f"「{req.product.name}」关联的 {len(req.source_videos)} 场直播回放里，主播几乎没有穿或展示这件"
                               f"（画面里多是别的款）：剪不出这件的成片。请核对回放里这件的时间段，或改用素材模式")
    out["next_replay"] = bool(short and not state.get("time_hint") and n + 1 < len(req.source_videos))
    out["shows_product"] = not short
    if not out["next_replay"] and ctx.rules.finish:
        _get_ready(ctx)
    if out["next_replay"]:
        out["replay_n"] = n + 1
        out["flags"] = flags + [f"replay_skipped:{blocks.asset_id}"]
    return out


LATER_TAKES = 2  # stretches tried again from after a refused opening, at most (one review call each)
MEND_ROUNDS = 3  # a stretch's seams trimmed back this many clauses at most (each round: listening only, no model)
# A refused stretch whose clean part is nearly long enough is topped up with a short stretch from elsewhere in her talk,
# joined after it, as the editors join lines (奶芙蜜桃, 2026-12-07: 33 s of 10 good sentences ending well, 36 s needed,
# the cut lists made instead)
TOPUP_SHARE = 0.8  # of the length needed, at least, in the clean part
TOPUP_EXTRA_MS = 8000  # the added stretch: what is missing, up to this much more
TOPUP_TRIES = 2  # added stretches tried (one review call each)


HOOK_MS = (1500, 7000)  # an opening sentence: this long at her own pace (the editors' hooks run 2-5 s)
HOOK_KEEP_MS = 5000  # an opening that names the piece is kept without asking only when it is a hook this short
HOOK_CANDIDATES = 12
MAX_HOOK_DROP = 3  # of the narration's first sentences, left out at most
# the editors' first lines start on the piece, never on a filler or a link to what came before (一帘竹吟, 2026-12-08:
# 「就这种，就是我们身上这种打底衫…」 was picked over 「这个小打底我自己非常非常喜欢」)
HOOK_FILLER = re.compile(r"^(就|那|嗯|呃|啊|哎|哇|对|看|而且|然后|所以|但|因为|其实|反正)")
HEAD_SENTENCES = 4  # of the narration, shown to the hook agent (it may leave out up to 3)


def hook_front(ctx: RunContext, req, clauses: Transcript, inp: SelectInput, rows: list[dict], clean,
               quotes: QuoteList) -> tuple:
    """(narration, trace entries, flags): opened on her strongest sentence about the piece when it doesn't open like
    the editors' cuts (「这个树莓粉的毛衣主打的就是一个颜色超级好看」), with the weak lead-in it replaces left out. The
    sentence is her own, from elsewhere in the replay, set apart by pauses; heard and reviewed as joined. One hook call
    and one review call a video; anything that doesn't check out leaves the narration as it was (2026-12-08: openings
    like 「你穿个打底裤，它是不是盖住屁股了，对呀」 and 「看腰身感」 were what most set ours apart from the editors')."""
    from ..agents.hook import HookAgent, HookInput, TimedCandidate, TimedLine

    if not (ctx.limits.hook_front and rows and clean and quotes.quotes):
        return quotes, [], []
    by_i = {c.i: c for c in clauses.lines}
    calls = [*ctx.rules.live_room_phrases, *ctx.rules.chat_phrases, *ROOM_CALLS]
    sents = sentences(inp, rows)
    before, after = set(clean[0]), set(clean[1])
    used = {i for q in quotes.quotes for i in q.line_ids}
    of = {i: k for k, s in enumerate(sents) for i in s["ids"]}
    head: list[tuple] = []  # the narration's first sentences: (sentence, its clauses)
    for i in (i for q in quotes.quotes for i in q.line_ids):
        k = of.get(i)
        if head and (k is None or k == head[-1][0]):
            head[-1][1].append(i)
        elif len(head) == HEAD_SENTENCES + 1:
            break
        else:
            head.append((k, [i]))
    head = head[:HEAD_SENTENCES]
    def secs(ids) -> float:
        return round((by_i[ids[-1]].end_ms - by_i[ids[0]].start_ms) / 1000, 1)

    opening = "".join(by_i[i].text for i in head[0][1]) if head else ""
    if (opening and names_it(opening, req.product) and not HOOK_FILLER.match(opening) and not CHATTY.search(opening)
            and secs(quotes.quotes[0].line_ids) * 1000 <= HOOK_KEEP_MS):
        return quotes, [], ["hook_front:opens_on_the_piece"]  # a short line on the piece: kept, not asked
    # a long first line is an explanation, not a hook, however it starts: 「这个大衣有两个非常两百分的穿法，一种是…
    # 还有一种是…」 (13.6 s) opened 人间晚秋; the user (2026-12-08): "not engaging enough for the opening, it would fit
    # better in the middle"
    cands = [s for s in sents if s["usable"] and HOOK_MS[0] <= s["end"] - s["start"] <= HOOK_MS[1]
             and not set(s["ids"]) & used and opens(s, inp, calls, before)  # names it or its look (take.opens)
             and not HOOK_FILLER.match(s["text"])
             and s["ids"][-1] in after and not bad_ending(s["text"], calls)]
    # her own later sentences in the narration may open it too, moved to the front, the rest as it was (人间晚秋,
    # 2026-12-09: its 4th sentence 「黄黑皮穿这个颜色是很显白的」 is an editor's opening, while the hook could only come
    # from five weak lines elsewhere)
    moved = [dict(sents[k], head=n) for n, (k, ids) in enumerate(head)
             if n and k is not None and set(sents[k]["ids"]) == set(ids) and sents[k]["usable"]
             and HOOK_MS[0] <= sents[k]["end"] - sents[k]["start"] <= HOOK_MS[1]
             and opens(sents[k], inp, calls, before) and not HOOK_FILLER.match(sents[k]["text"])
             and ids[-1] in after and not bad_ending(sents[k]["text"], calls)]
    cands.sort(key=lambda s: (s["topic"] not in ("上身效果", "版型", "颜色", "面料"), -s["w"], s["end"] - s["start"]))
    cands = moved + cands[:HOOK_CANDIDATES - len(moved)]
    if not cands:
        return quotes, [], ["hook_front:no_candidates"]
    ask = HookInput(product=req.product,
                    head=[TimedLine(seq=n, text="".join(by_i[i].text for i in ids), secs=secs(ids))
                          for n, (_, ids) in enumerate(head)],
                    candidates=[TimedCandidate(n=n, text=s["text"], topic=s["topic"], in_head=s.get("head", -1),
                                               secs=round((s["end"] - s["start"]) / 1000, 1)) for n, s in enumerate(cands)])
    try:
        got = _again(lambda: HookAgent().run_cached(ask, ctx.models, ctx.store))
    except Exception as e:  # noqa: BLE001  the narration as it was
        return quotes, [], [f"hook_front_failed:{type(e).__name__}"]
    entries = [trace("select_quotes", got)]
    answer = got.output
    if answer.hook < 0 and not answer.drop_head:
        return quotes, entries, ["hook_front:kept"]
    if answer.hook < 0:  # no candidate: it starts on one of its own later sentences (红蔷迷梦, 2026-12-08)
        h, first = None, None
    else:
        h = cands[answer.hook]
        ids = list(range(h["ids"][0], h["ids"][-1] + 1))
        first = Quote(seq=1, asset_id=inp.asset_id, line_ids=ids, text="".join(by_i[i].text for i in ids),
                      role="opening", point=h["topic"] or "卖点", reason=f"剪辑师式开头：{answer.why}"[:80])
    lo, hi = enough_ms(ctx, req, ctx.limits.min_tempo), most_ms(ctx, req)
    # the lead-in the agent would leave out; fewer sentences when that cut isn't at a pause or leaves it too short
    # a lead-in that names the piece cleanly stays: it follows the new opening well (一帘竹吟, 2026-12-08: 「这个小打底
    # 我自己非常非常喜欢」 was left out after 「长款的盖住肚子」, and nothing said what it was any more)
    names = [k for k, (_, ids) in enumerate(head) if names_it("".join(by_i[i].text for i in ids), req.product)
             and not HOOK_FILLER.match(by_i[ids[0]].text)]
    def attempt(first, h, drops) -> tuple:  # (narration or None, flags)
        why, new, drop = "", None, set()
        gone = set(h["ids"]) if h and "head" in h else set()  # moved to the front: not said twice
        for d in drops:
            drop = {i for _, ids in head[:d] for i in ids}
            rest = []
            for q in quotes.quotes:
                runs: list[list[int]] = [[]]
                for i in q.line_ids:  # a quote the moved sentence sat inside is two quotes now, either side of it
                    if i in gone:
                        runs.append([])
                    elif i not in drop:
                        runs[-1].append(i)
                rest += [q.model_copy(update={"line_ids": ids, "text": "".join(by_i[i].text for i in ids)})
                         for ids in runs if ids]
            if not rest or (drop and (rest[0].line_ids[0] not in before or HOOK_FILLER.match(rest[0].text))):
                why = why or "no_pause_after_the_left_out_head"
                continue
            lead = [first] if first is not None else []
            maybe = [x.model_copy(update={"seq": k + 1, "role": "opening" if k == 0 else "ending" if k == len(rest) + len(
                lead) - 1 else "middle"}) for k, x in enumerate([*lead, *rest])]
            maybe = _longer_to(maybe, lo, by_i, sents, after, calls)  # too short without the lead-in: on as she talks on
            maybe = _cut_middle(maybe, hi, by_i, of, before, after)  # the hook made it too long: a sentence from the
            maybe = _shorter_to(maybe, hi, by_i, of, sents, after, calls)  # middle goes, else its end is cut back
            total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in maybe)
            if not lo <= total <= hi:
                why = why or f"length_{total // 1000}s"
                continue
            new = maybe
            break
        if new is None:
            return None, [f"hook_front:{why}"]
        out = quotes.model_copy(update={"quotes": new})
        rough = _rough(ctx, clauses, out)
        if 1 in rough or (drop and "开头" in rough.get(2, "")):
            return None, [f"hook_front:rough:{rough.get(1) or rough.get(2)}"[:80]]
        review = ReviewInput(product=req.product, lines=[FinalLine(seq=q.seq, text=q.text) for q in new])
        try:
            checked = _again(lambda: ReviewAgent().run_cached(review, ctx.models, ctx.store))
        except Exception as e:  # noqa: BLE001
            return None, [f"hook_front_unreviewed:{type(e).__name__}"]
        entries.append(trace("select_quotes", checked))
        bad = {x.seq: x for x in checked.output.lines if not x.ok}
        if 1 in bad or 2 in bad:
            x = bad.get(1) or bad[2]
            return None, [f"hook_front:refused:{x.seq}:{x.kind}"]
        said = h["text"][:16] if h else "from:" + new[0].text[:12]
        return out, [f"hook_front:{said}|drop{len({k for k, _ in head if set(_) & drop})}"]


    drops = ([answer.drop_head] if first is None  # exactly there: it is the sentence chosen to open on
             else range(min(answer.drop_head, names[0] if names else answer.drop_head), -1, -1))
    out, more = attempt(first, h, drops)
    if out is None and first is not None and any(x.startswith(("hook_front:refused:1", "hook_front:rough"))
                                                 for x in more):
        # the hook was refused: one of its own next sentences that names the piece opens it instead (红蔷迷梦,
        # 2026-12-08: 「它还不是那种薄薄溜溜的打底，它是里面磨毛」 after 「你穿个打底裤…对呀」)
        k = next((k for k in names if 0 < k <= MAX_HOOK_DROP and head[k][1][0] in before
                  and not CHATTY.search("".join(by_i[i].text for i in head[k][1]))), None)
        if k is not None:
            again, more2 = attempt(None, None, [k])
            more += more2
            out = again
    return (out or quotes), entries, more


CLOSE_MS = (1200, 7000)  # a closing sentence: this long at her own pace
CLOSE_TOPICS = ("搭配场景", "上身效果", "颜色", "版型")  # what the editors' last lines are about


def _units(quotes: list, of: dict) -> list[list[int]]:
    """The narration's sentences, in order: the clauses of each (a clause between two filed sentences goes with the one
    before)."""
    units: list[list[int]] = []
    for q in quotes:
        for n, i in enumerate(q.line_ids):
            if units and n and (of.get(i) is None or of.get(i) == of.get(units[-1][0])):
                units[-1].append(i)
            else:
                units.append([i])
    return units


def close_end(ctx: RunContext, req, clauses: Transcript, inp: SelectInput, rows: list[dict], clean,
              quotes: QuoteList, flagged: list[str] = ()) -> tuple:
    """(narration, trace entries, flags): ended on her line that sums the piece up when it doesn't end like the editors'
    cuts (「这个裤子其实很好搭，你配彩色呀，你配基础色是都没问题啊」), with the weak tail it replaces left out; her own
    sentence from elsewhere in the replay, set apart by pauses, heard and reviewed as joined. One close call and one
    review call a video; anything that doesn't check out leaves it as it was (寒屿清川, 2026-12-08: it stopped on
    「它是这种防风领的」)."""
    from ..agents.close import CloseAgent, CloseInput
    from ..agents.hook import HeadLine, HookCandidate

    if not (ctx.limits.close_end and rows and clean and quotes.quotes):
        return quotes, [], []
    by_i = {c.i: c for c in clauses.lines}
    calls = [*ctx.rules.live_room_phrases, *ctx.rules.chat_phrases, *ROOM_CALLS]
    sents = sentences(inp, rows)
    before, after = set(clean[0]), set(clean[1])
    used = {i for q in quotes.quotes for i in q.line_ids}
    of = {i: k for k, s in enumerate(sents) for i in s["ids"]}
    lo, hi = enough_ms(ctx, req, ctx.limits.min_tempo), most_ms(ctx, req)
    # a line near the end the narration review refused (`narration:` flags) goes, and a close takes its time
    # (温润素言, 2026-12-08: 「因为我说实话…所以我们就是正常的裤长」 couldn't be left out: too short without it)
    heads = [re.sub(r"[\s,，。.!！?？、]", "", f.partition(":")[2].partition("：")[0])[:8]
             for f in flagged if f.startswith("narration:")]
    base = list(quotes.quotes)
    out_k = [k for k, q in enumerate(base) if 0 < k and k >= len(base) - 3
             and any(h and h in re.sub(r"[\s,，。.!！?？、]", "", q.text) for h in heads)]
    base = [q for k, q in enumerate(base) if k not in out_k]
    need = max(0, lo - sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in base)) if out_k else 0
    original, quotes = quotes, quotes.model_copy(update={"quotes": base})
    tail = _units(quotes.quotes, of)[-HEAD_SENTENCES:]
    first_used = quotes.quotes[0].line_ids
    cands = [s for s in sents if s["usable"] and CLOSE_MS[0] <= s["end"] - s["start"] <= CLOSE_MS[1]
             and not set(s["ids"]) & used and s["ids"][0] in before and s["ids"][-1] in after
             and not bad_ending(s["text"], calls) and not CHATTY.search(s["text"]) and not HOOK_FILLER.match(s["text"])
             and not dangling_end(s["text"], calls)]
    cands.sort(key=lambda s: (s["topic"] not in CLOSE_TOPICS, -s["w"], s["end"] - s["start"]))
    cands = cands[:HOOK_CANDIDATES]
    if not cands or not tail:
        return original, [], ["close_end:no_candidates"]
    ask = CloseInput(product=req.product, need_secs=round(need / 1000, 1),
                     tail=[HeadLine(seq=n, text="".join(by_i[i].text for i in ids)) for n, ids in enumerate(tail)],
                     candidates=[HookCandidate(n=n, text=s["text"], topic=s["topic"]) for n, s in enumerate(cands)])
    try:
        got = _again(lambda: CloseAgent().run_cached(ask, ctx.models, ctx.store))
    except Exception as e:  # noqa: BLE001  the narration as it was
        return original, [], [f"close_end_failed:{type(e).__name__}"]
    entries = [trace("select_quotes", got)]
    answer = got.output
    if answer.close < 0:
        return original, entries, ["close_end:kept"]
    c = cands[answer.close]
    ids = list(range(c["ids"][0], c["ids"][-1] + 1))
    last = Quote(seq=0, asset_id=inp.asset_id, line_ids=ids, text="".join(by_i[i].text for i in ids),
                 role="ending", point=c["topic"] or "卖点", reason=f"剪辑师式收尾：{answer.why}"[:80])
    why, new = "", None
    for d in range(answer.drop_tail, -1, -1):
        drop = {i for ids_ in tail[len(tail) - d:] for i in ids_} if d else set()
        rest = []
        for q in quotes.quotes:
            keep = [i for i in q.line_ids if i not in drop]
            if keep:
                rest.append(q.model_copy(update={"line_ids": keep, "text": "".join(by_i[i].text for i in keep)}))
        if not rest or rest[0].line_ids[0] != first_used[0] or (drop and rest[-1].line_ids[-1] not in after):
            why = why or "no_pause_before_the_left_out_tail"
            continue
        maybe = [x.model_copy(update={"seq": k + 1, "role": "opening" if k == 0 else "ending" if k == len(rest)
                                      else "middle"}) for k, x in enumerate([*rest, last])]
        maybe = _cut_middle(maybe, hi, by_i, of, before, after)
        total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in maybe)
        if not lo <= total <= hi:
            why = why or f"length_{total // 1000}s"
            continue
        new = maybe
        break
    if new is None:
        return original, entries, [f"close_end:{why}"]
    out = quotes.model_copy(update={"quotes": new})
    rough = _rough(ctx, clauses, out)
    n = len(new)
    if n in rough or (n - 1 in rough and "结尾" in rough[n - 1]):
        return original, entries, [f"close_end:rough:{rough.get(n) or rough.get(n - 1)}"[:80]]
    review = ReviewInput(product=req.product, lines=[FinalLine(seq=q.seq, text=q.text) for q in new])
    try:
        checked = _again(lambda: ReviewAgent().run_cached(review, ctx.models, ctx.store))
    except Exception as e:  # noqa: BLE001
        return original, entries, [f"close_end_unreviewed:{type(e).__name__}"]
    entries.append(trace("select_quotes", checked))
    bad = {x.seq: x for x in checked.output.lines if not x.ok}
    if n in bad or n - 1 in bad:
        x = bad.get(n) or bad[n - 1]
        return original, entries, [f"close_end:refused:{x.seq}:{x.kind}"]
    return out, entries, [f"close_end:{c['text'][:16]}|drop{answer.drop_tail}"]


JUMP_START = re.compile(r"^(因为|但是|但)")  # a sentence that leans on the one before it (所以 often doesn't:
# 「所以我为什么要给你们做莱赛尔山羊绒羊驼毛」 after 「单穿都好看」; the review hears a real jump)


def _without_ids(quotes: list, gone: set, by_i: dict) -> list:
    """The narration without these clauses: a line they leave a gap in becomes two (a seam, cut where she pauses)."""
    out = []
    for q in quotes:
        run: list[int] = []
        for i in q.line_ids:
            if i in gone:
                if run:
                    out.append(q.model_copy(update={"line_ids": run, "text": "".join(by_i[x].text for x in run)}))
                run = []
            else:
                run.append(i)
        if run:
            out.append(q.model_copy(update={"line_ids": run, "text": "".join(by_i[x].text for x in run)}))
    return [x.model_copy(update={"seq": k + 1, "role": "opening" if k == 0 else "ending" if k == len(out) - 1
                                 else "middle"}) for k, x in enumerate(out)]


def tighten_middle(ctx: RunContext, req, clauses: Transcript, inp: SelectInput, rows: list[dict], clean,
                   quotes: QuoteList) -> tuple:
    """(narration, trace entries, flags): without the runs of sentences an editor would cut from its middle — an
    argument with the room, a point said twice, step-by-step how-to (亦安时予, 2026-12-08: 「你可以要求卫衣要做厚…这么厚
    干嘛呀」). A run goes only where she pauses on both sides, the sentence after it doesn't lean on it (所以, 因为…),
    and the narration stays long enough (running on as she talks on, if need be); heard and reviewed as cut. One
    tighten call and one review call a video; anything that doesn't check out leaves it as it was."""
    from ..agents.tighten import TightenAgent, TightenInput, TightLine

    if not (ctx.limits.tighten_middle and rows and clean and len(quotes.quotes) and quotes.quotes):
        return quotes, [], []
    by_i = {c.i: c for c in clauses.lines}
    calls = [*ctx.rules.live_room_phrases, *ctx.rules.chat_phrases, *ROOM_CALLS]
    sents = sentences(inp, rows)
    before, after = set(clean[0]), set(clean[1])
    of = {i: k for k, s in enumerate(sents) for i in s["ids"]}
    units = _units(quotes.quotes, of)
    if len(units) < 5:
        return quotes, [], ["tighten:short"]

    def ms(qs):
        return sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in qs)

    lo = enough_ms(ctx, req, ctx.limits.min_tempo)
    total = ms(quotes.quotes)
    ask = TightenInput(product=req.product, most_secs=round(max(0.0, total - lo) / 1000 + TALKS_ON_MOST_MS / 1000, 1),
                       lines=[TightLine(seq=n, text="".join(by_i[i].text for i in ids),
                                        secs=round((by_i[ids[-1]].end_ms - by_i[ids[0]].start_ms) / 1000, 1))
                              for n, ids in enumerate(units)])
    try:
        got = _again(lambda: TightenAgent().run_cached(ask, ctx.models, ctx.store))
    except Exception as e:  # noqa: BLE001  the narration as it was
        return quotes, [], [f"tighten_failed:{type(e).__name__}"]
    entries, flags = [trace("select_quotes", got)], []
    gone: set[int] = set()
    out = list(quotes.quotes)
    edges: list[tuple[int, int]] = []  # (last clause before a cut, first clause after it)
    for c in got.output.cuts:
        why = ""
        # as asked, else a sentence wider at its end or its start: one more where she pauses, or past a 「因为」
        for first, last in ((c.first, c.last), (c.first, c.last + 1), (c.first - 1, c.last)):
            if not 0 < first <= last < len(units) - 1:
                continue
            run = {i for ids in units[first:last + 1] for i in ids}
            prev, nxt = units[first - 1], units[last + 1]
            if run & gone or set(prev) & gone or set(nxt) & gone:
                why = why or "overlaps"
                continue
            if prev[-1] not in after or nxt[0] not in before:
                why = why or "no_pause"
                continue
            if JUMP_START.match(by_i[nxt[0]].text):
                why = why or "next_leans_on_it"
                continue
            maybe = _without_ids(quotes.quotes, gone | run, by_i)
            maybe = _longer_to(maybe, lo, by_i, sents, after, calls)
            if ms(maybe) < lo:
                why = why or "too_short"
                continue
            gone |= run
            out = maybe
            edges.append((prev[-1], nxt[0]))
            why = ""
            break
        if why:
            flags.append(f"tighten:{c.first}-{c.last}:{why}")
    if not gone:
        return quotes, entries, flags + ["tighten:none"]
    for attempt in range(2):  # a sentence next to a cut the review refuses (the rest of the same argument) goes too,
        new = quotes.model_copy(update={"quotes": out})  # and it is heard and reviewed once more
        at = {k for k, q in enumerate(out, 1) for a, b in edges if q.line_ids[-1] == a or q.line_ids[0] == b}
        rough = _rough(ctx, clauses, new)
        if any(k in rough and any(w in rough[k] for w in ("开头", "结尾", "断在词中间")) for k in at):
            return quotes, entries, flags + ["tighten:rough"]
        review = ReviewInput(product=req.product, lines=[FinalLine(seq=q.seq, text=q.text) for q in out])
        try:
            checked = _again(lambda r=review: ReviewAgent().run_cached(r, ctx.models, ctx.store))
        except Exception as e:  # noqa: BLE001
            return quotes, entries, flags + [f"tighten_unreviewed:{type(e).__name__}"]
        entries.append(trace("select_quotes", checked))
        bad = {x.seq: x for x in checked.output.lines if not x.ok}
        wrong = sorted(k for k in bad if k in at or k == len(out))
        if not wrong:
            break
        x = bad[wrong[0]]
        refused = set(out[wrong[0] - 1].line_ids)
        more = [ids for ids in units[1:-1] if set(ids) <= refused]  # whole inner sentences of that line
        grow = {i for ids in more for i in ids}
        if attempt or not more or grow != refused:
            return quotes, entries, flags + [f"tighten:refused:{x.seq}:{x.kind}"]
        k0, k1 = units.index(more[0]), units.index(more[-1])
        prev, nxt = units[k0 - 1], units[k1 + 1]
        if (prev[-1] not in after and set(prev) - gone) or (nxt[0] not in before and set(nxt) - gone):
            return quotes, entries, flags + [f"tighten:refused:{x.seq}:{x.kind}"]
        maybe = _longer_to(_without_ids(quotes.quotes, gone | grow, by_i), lo, by_i, sents, after, calls)
        if ms(maybe) < lo:
            return quotes, entries, flags + [f"tighten:refused:{x.seq}:{x.kind}:too_short_without_it"]
        gone |= grow
        out = maybe
        lasts = {q.line_ids[-1] for q in out}
        firsts = {q.line_ids[0] for q in out}
        edges = [(a, b) for a, b in ((q.line_ids[-1], r.line_ids[0]) for q, r in zip(out, out[1:]))
                 if a in lasts and b in firsts]
        flags.append(f"tighten:also:{x.seq}:{x.kind}")
    return new, entries, flags + [f"tighten:{(total - ms(out)) // 1000}s_out"]


TALKS_ON_GAP_MS = 1500  # between two of her sentences, at most, for the narration to run on into the next
TALKS_ON_MOST_MS = 12_000  # added at its end, at most


def _longer_to(quotes: list, least: float, by_i: dict, sents: list, after: set, calls: list[str]) -> list:
    """The narration run on past its end into what she says next, sentence by sentence, until it is `least` ms long
    (at her pace) and ends where she pauses on a sentence that can close a video. Leaving out a weak lead-in made
    亦安时予's too short (2026-12-08). As it was when her talk doesn't run on that way."""
    def ms(qs):
        return sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in qs)

    if ms(quotes) >= least:
        return quotes
    last_id = quotes[-1].line_ids[-1]
    nxt = [x for x in sents if x["ids"][0] > last_id]
    ids, end_ms, added = list(quotes[-1].line_ids), by_i[last_id].end_ms, 0
    for x in nxt:
        if not x["usable"] or x["start"] - end_ms > TALKS_ON_GAP_MS:
            break
        added += x["end"] - max(x["start"], end_ms)
        if added > TALKS_ON_MOST_MS:
            break
        ids = list(range(ids[0], x["ids"][-1] + 1))
        end_ms = x["end"]
        out = [*quotes[:-1], quotes[-1].model_copy(update={"line_ids": ids, "text": "".join(
            by_i[i].text for i in ids if i in by_i)})]
        if ms(out) >= least and ids[-1] in after and not bad_ending(x["text"], calls):
            return out
    return quotes


CUT_MIDDLE_MOST = 3  # sentences in a row, at most, taken out of the middle to make room for the opening


def _cut_middle(quotes: list, most: float, by_i: dict, of: dict, before: set, after: set) -> list:
    """The narration at most `most` ms (at her pace) by taking out the fewest sentences in a row from inside one of
    its lines, the latest such run (the opening and the closing sentence stay), where she pauses on both sides. The
    close is what the editors end on (寒屿清川, 2026-12-08: cut back from its end, it closed on 「袖口…做了那种抽绳」
    instead of 「穿起来很利索很俏皮，主要颜色好看」). As it was when no such run does it."""
    def span(ids):
        return by_i[ids[-1]].end_ms - by_i[ids[0]].start_ms

    def ms(qs):
        return sum(span(q.line_ids) for q in qs)

    total = ms(quotes)
    if total <= most:
        return quotes
    best = None  # (sentences out, -position, quote index, from, to)
    for qi in range(1, len(quotes)):
        units: list[list[int]] = []
        for i in quotes[qi].line_ids:
            if units and (of.get(i) is None or of.get(i) == of.get(units[-1][0])):
                units[-1].append(i)
            else:
                units.append([i])
        last_q = qi == len(quotes) - 1
        for u in range(1, len(units) - 1 if last_q else len(units) - 1):
            for n in range(1, CUT_MIDDLE_MOST + 1):
                if u + n >= len(units):
                    break
                head, tail = [i for x in units[:u] for i in x], [i for x in units[u + n:] for i in x]
                if head[-1] not in after or tail[0] not in before:
                    continue
                if total - span(quotes[qi].line_ids) + span(head) + span(tail) <= most:
                    key = (n, -u - qi * 1000, qi, u, u + n)
                    best = key if best is None or key < best else best
                    break
    if best is None:
        return quotes
    _, _, qi, u, v = best
    units = []
    for i in quotes[qi].line_ids:
        if units and (of.get(i) is None or of.get(i) == of.get(units[-1][0])):
            units[-1].append(i)
        else:
            units.append([i])
    head, tail = [i for x in units[:u] for i in x], [i for x in units[v:] for i in x]
    q = quotes[qi]
    parts = [q.model_copy(update={"line_ids": ids, "text": "".join(by_i[i].text for i in ids)}) for ids in (head, tail)]
    out = [*quotes[:qi], *parts, *quotes[qi + 1:]]
    return [x.model_copy(update={"seq": k + 1, "role": "opening" if k == 0 else "ending" if k == len(out) - 1
                                 else "middle"}) for k, x in enumerate(out)]


def _shorter_to(quotes: list, most: float, by_i: dict, of: dict, sents: list, after: set, calls: list[str]) -> list:
    """The narration cut back from its end, a sentence at a time, to at most `most` ms (at her pace): only where she
    pauses after the new last sentence and it can end a video. As it was when that can't be done."""
    def ms(qs):
        return sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in qs)

    out = list(quotes)
    while ms(out) > most and len(out) > 1:
        last = out[-1]
        k = of.get(last.line_ids[-1])
        ids = [i for i in last.line_ids if of.get(i) != k] if k is not None else []
        while ids and of.get(ids[-1]) is None:  # clauses between sentences go with the one before
            ids.pop()
        if not ids:
            out = out[:-1]
        else:
            out[-1] = last.model_copy(update={"line_ids": ids, "text": "".join(by_i[i].text for i in ids)})
        end = out[-1].line_ids[-1]
        if end not in after or bad_ending(sents[of[end]]["text"] if of.get(end) is not None else "", calls):
            continue  # not an ending: on to the sentence before it
    last = out[-1].line_ids[-1]
    ok = last in after and of.get(last) is not None and not bad_ending(sents[of[last]]["text"], calls)
    return out if ok and ms(out) <= most else quotes


QUOTED = re.compile(r"[“「]([^”」]{2,})[”」]")  # 「成分」 too: a rule finding names one word (人间晚秋, 2026-12-08)


def flagged_clauses(ctx: RunContext, state: RunState, clauses: Transcript) -> dict[int, str]:
    """{clause: why} for the words the last review must have changed (its content fixes): the quoted words of a
    finding, within the shot it is about, or the whole shot when nothing quoted is found there. A rework then tries
    her stretches again without them, instead of leaving the one-stretch narration for the cut lists (奶芙蜜桃,
    2026-12-07: one opening sentence implied a child's size, and the whole stretch was dropped)."""
    from ..contracts import Plan, Review

    if not state.get("review") or not state.get("plan"):
        return {}
    review, plan = load(ctx, state, "review", Review), load(ctx, state, "plan", Plan)
    if review.verdict != "revise":
        return {}
    by_seq, text = {sh.seq: sh.source_line_ids for sh in plan.shots}, {c.i: c.text for c in clauses.lines}
    out: dict[int, str] = {}
    for f in review.findings:
        if f.severity != "fix" or f.fix_at != "content" or f.seq not in by_seq:
            continue
        ids = [i for i in by_seq[f.seq] if i in text]
        said = [plain(q) for q in QUOTED.findall(f.detail)]
        hit = [i for i in ids if any(_overlap(plain(text[i]), q) for q in said)]
        if not hit and not said and ids:  # a cut that sounds wrong names its edge: only that clause, not the shot
            hit = ([ids[0]] if "开头" in f.detail else []) + ([ids[-1]] if "结尾" in f.detail else [])
            # (人间晚秋, 2026-12-08: 「结尾没有停顿」 on the take's first shot flagged all 17 of its clauses, every
            # stretch was refused and the cut lists, with the same flagged claims, went out instead)
        out |= dict.fromkeys(hit or ids, f"复审：{f.detail[:40]}")
    return out


def _overlap(a: str, b: str, least: int = 4) -> bool:
    """Do the two share a run of at least `least` characters (or is the shorter one inside the other)?"""
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    if short in long_:
        return True
    return any(short[k:k + least] in long_ for k in range(len(short) - least + 1))


def _ms(kept: list[dict]) -> int:
    return sum(s["end"] - s["start"] for s in kept)


def _from_takes(ctx: RunContext, req, clauses: Transcript, inp: SelectInput, rows: list[dict], clean) -> tuple:
    """(what _best_of returns, or None; trace entries; flags): the narration as one stretch of her talking
    (clipflow/nodes/take.py), reviewed sentence by sentence and listened to at its seams. A refused stretch is not cut
    down line by line (that left 14 s of 浪漫琦梦's 55 s, 2026-12-03): the next stretch is tried, and when none passes,
    the cut lists as before. One review call a stretch, no other model."""
    calls = [*ctx.rules.live_room_phrases, *ctx.rules.chat_phrases, *ROOM_CALLS]
    lo, hi = enough_ms(ctx, req, ctx.limits.min_tempo), most_ms(ctx, req)  # played a little slower if need be
    found = takes(inp, rows, clean, lo, hi, calls)
    entries, flags = [], [f"takes:{len(found)}"]
    def at_cuts(rough: dict) -> dict:  # a stretch is her own words in her order: only its cuts can sound wrong; a word
        # heard otherwise inside (「恰罢手珠的」 for 「掐把」) is the transcript's, and the captions' proofreading fixes it
        return {k: v for k, v in rough.items() if any(w in v for w in ("开头", "结尾", "断在词中间"))}

    def heard(kept: list[dict], name: str, strict: bool = False) -> list[dict] | None:  # heard first: free; the
        # review is a paid call. strict: a line the listening can't verify fails too (the plan review refuses it)
        found = _rough(ctx, clauses, as_quotes(inp, kept))
        if not (rough := found if strict else at_cuts(found)):
            return kept
        if clean is None:
            flags.append(f"{name}_rough:{len(rough)}")
            return None
        # a seam that sounds wrong: trimmed to where she stops and heard again (no model), not the stretch dropped
        mended, still = as_quotes(inp, kept), rough
        for _ in range(MEND_ROUNDS):  # one clause back may still run on (温润素言's two stretches, 2026-12-04)
            mended, _, still = _mend(ctx, req, clauses, mended, still, clean, set())
            if not still:
                break
        ids = {i for q in mended.quotes for i in q.line_ids}
        kept = [s for s in kept if set(s["ids"]) <= ids]
        if still or not kept or _ms(kept) < lo:
            flags.append(f"{name}_rough:{len(rough)}")
            return None
        flags.append(f"{name}_mended:{len(rough)}")
        return kept

    seen, later, short = [[x["ids"] for x in t] for t in found], 0, None
    for n, kept in enumerate(found, 1):
        kept, moved = arrange(inp, kept, clean, calls) if ctx.limits.arrange_takes else (kept, 0)  # take.ARC
        if moved:
            flags.append(f"take_{n}_arranged:{moved}")
        kept = heard(kept, f"take_{n}")
        if kept is None:
            continue
        ask = ReviewInput(product=req.product, lines=[FinalLine(seq=k, text=s["text"]) for k, s in enumerate(kept)])
        try:
            got = _again(lambda a=ask: ReviewAgent().run_cached(a, ctx.models, ctx.store))
        except Exception as e:  # noqa: BLE001  the cut lists then
            flags.append(f"take_unreviewed:{type(e).__name__}")
            break
        entries.append(trace("select_quotes", got))
        wrong = {x.seq for x in got.output.lines if not x.ok}
        better = refine(inp, kept, wrong, clean, calls, lo) if wrong else kept
        better = fit(better, lo, hi, calls) if better else None  # back to the video's length, ending on a close
        if better is None:
            flags.append(f"take_{n}_refused:" + ",".join(sorted({x.kind for x in got.output.lines if not x.ok})))
            part = refine(inp, kept, wrong, clean, calls, 0) if wrong else kept
            part = fit(part, 0, hi, calls) if part else None
            if part and _ms(part) >= TOPUP_SHARE * lo and (short is None or _ms(part) > _ms(short[0])):
                short = (part, n)
            if 0 in wrong and later < LATER_TAKES:  # the opening went: the stretch again from its first good sentence,
                start = next((k for k in range(len(kept)) if k not in wrong), None)  # on past where it ended
                if start is not None:  # (亦安时予, 2026-12-07: 7 good sentences after 3 refused ones, too short alone)
                    again = takes(inp, [r for r in rows if r["start_ms"] >= kept[start]["start"] - 50], clean, lo, hi,
                                  calls)
                    fresh = next((t for t in again if [x["ids"] for x in t] not in seen), None)
                    if fresh is not None:
                        found.append(fresh)
                        seen.append([x["ids"] for x in fresh])
                        later += 1
                        flags.append(f"take_{n}_retried_from_{start}")
                    else:
                        flags.append(f"take_{n}_no_longer_stretch:{len(again)}")
            continue
        quotes = as_quotes(inp, better)
        if [x["ids"] for x in better] != [x["ids"] for x in kept] and (rough := at_cuts(_rough(ctx, clauses, quotes))):
            flags.append(f"take_{n}_rough_after_review:{len(rough)}")
            continue
        flags.append(f"take_used:{n}:{len(better)}/{len(kept)}")
        return (got, quotes, None, [], [], []), entries, flags
    if short is not None and clean is not None:
        part, n = short
        a, b = part[0]["start"], part[-1]["end"]
        others = [r for r in rows if r["end_ms"] <= a - 50 or r["start_ms"] >= b + 50]
        need = lo - _ms(part)
        before, after = set(clean[0]), set(clean[1])
        extras = [x for x in takes(inp, others, clean, need, need + TOPUP_EXTRA_MS, calls, most=8)  # set apart by her pauses:
                  if x[0]["ids"][0] in before and x[-1]["ids"][-1] in after]  # a cut there can't land on a word
        asked = 0
        for m, extra in enumerate(extras, 1):
            if asked >= TOPUP_TRIES:
                break
            both = heard(part + [dict(extra[0], seam=True), *extra[1:]], f"take_{n}_topup_{m}", strict=True)
            if both is None:
                continue
            asked += 1
            ask = ReviewInput(product=req.product, lines=[FinalLine(seq=k, text=s["text"]) for k, s in enumerate(both)])
            try:
                got = _again(lambda a=ask: ReviewAgent().run_cached(a, ctx.models, ctx.store))
            except Exception as e:  # noqa: BLE001  the cut lists then
                flags.append(f"take_unreviewed:{type(e).__name__}")
                break
            entries.append(trace("select_quotes", got))
            wrong = {x.seq for x in got.output.lines if not x.ok}
            better = refine(inp, both, wrong, clean, calls, lo) if wrong else both
            better = fit(better, lo, hi, calls) if better else None
            if better is None:
                flags.append(f"take_{n}_topup_{m}_refused:"
                             + ",".join(sorted({x.kind for x in got.output.lines if not x.ok})))
                continue
            quotes = as_quotes(inp, better)
            if [x["ids"] for x in better] != [x["ids"] for x in both] and (rough := at_cuts(_rough(ctx, clauses, quotes))):
                flags.append(f"take_{n}_topup_{m}_rough_after_review:{len(rough)}")
                continue
            flags.append(f"take_used:{n}+topup_{m}:{len(better)}/{len(both)}")
            return (got, quotes, None, [], [], []), entries, flags
    return None, entries, flags


def bare_answer(text: str) -> bool:
    """A clause that is only a reply word (「对的」, 「是吧」): cut off even where she runs on into it, the listening
    check placing the cut (人间晚秋, 2026-12-07: 「…很好看的，对的」 left half of it at the cut)."""
    from ..agents.cut import ANSWERS, _bare

    return _bare(text) in ANSWERS


def trim_room_tails(quotes, by_i: dict, calls: list[str], clean) -> tuple:
    """(the narration, what was taken off): each line without the clauses at its end that are a call to the live room
    or a bare answer (「…能做配色不完全可以吧是的来准备好打底衫所有女生人手一件」 closed 红蔷迷梦's first line, 2026-12-03),
    where she pauses before them. In code, after the model's pick: the pick is cached, and asking again costs a call
    a video. A line is never emptied; a cut that wouldn't land in a pause is left to the review."""
    after = set(clean[1]) if clean else None
    out, taken = [], []
    for n, q in enumerate(quotes.quotes):
        ids = list(q.line_ids)
        nxt = quotes.quotes[n + 1].line_ids[0] if n + 1 < len(quotes.quotes) else None
        while len(ids) > 1 and dangling_end(by_i[ids[-1]].text, calls):
            if after is None or ids[-2] in after or (bare_answer(by_i[ids[-1]].text) and nxt != ids[-1] + 1):
                # a bare answer the next line runs straight on from stays: cut out, half of it was left between the
                # two (人间晚秋, 2026-12-08: 「…也很好看的，对的，就这个颜色…」 came out 「…很好看呢，对，就这个颜色」)
                taken.append(by_i[ids.pop()].text[:12])
            elif len(ids) > 2 and dangling_end(by_i[ids[-2]].text, calls) and ids[-3] in after:
                # two of them run together, 「…很好看哦，对，而且」 (人间晚秋, 2026-12-08): both go, back to her pause
                taken += [by_i[ids.pop()].text[:12], by_i[ids.pop()].text[:12]]
            elif (k := _pause_back(ids, by_i, after)) is not None:
                # said in one breath, no pause before the dangling word: back to her last pause, when what goes is
                # short (人间晚秋, 2026-12-09: 「很好看了呀，很好看哦，对，而且」 at 40-120 ms gaps; 「而且」 was left)
                while len(ids) > k + 1:
                    taken.append(by_i[ids.pop()].text[:12])
            else:
                break
        out.append(q if len(ids) == len(q.line_ids) else
                   q.model_copy(update={"line_ids": ids, "text": "".join(by_i[i].text for i in ids)}))
    return quotes.model_copy(update={"quotes": out}), taken


TAIL_BACK_MS = 2000  # a dangling end is trimmed back to her last pause when no more than this goes (人间晚秋: 1.56 s)


def _pause_back(ids: list[int], by_i: dict, after: set | None) -> int | None:
    """The index in `ids` of the last clause she pauses after, when the clauses after it are short together
    (TAIL_BACK_MS) and one is left before it; else None."""
    if not after:
        return None
    for k in range(len(ids) - 2, 0, -1):
        if by_i[ids[-1]].end_ms - by_i[ids[k + 1]].start_ms > TAIL_BACK_MS:
            return None
        if ids[k] in after:
            return k
    return None


class NoProductFootage(ValueError):
    """None of the product's replays shows it enough to make a video of it: the run stops, saying so."""


_used_lock = threading.Lock()  # several videos are made at once
MAX_REMEMBERED = 4  # later ones may use a line again: a product has only so many good ones


def _used(ctx: RunContext, product: str) -> list[dict]:
    """The lines of the product's last videos: [{run, asset, spans: [(start, end, role)]}]."""
    return (ctx.store.get_cached(f"used-{product}") or {}).get("videos", [])


SAME = 0.5


def _share_used(ctx: RunContext, req, quotes: list, by_i: dict) -> float:
    """How much of this narration was in one of the product's last videos already."""
    mine = [(by_i[q.line_ids[0]].start_ms, by_i[q.line_ids[-1]].end_ms, q.asset_id) for q in quotes]
    total = sum(b - a for a, b, _ in mine)

    def shared(v):
        return sum(max(0, min(b, y) - max(a, x)) for a, b, asset in mine for x, y, _ in v["spans"] if asset == v["asset"])

    return max((shared(v) / max(1, total) for v in _used(ctx, req.product.name) if v["run"] != req.run_id), default=0.0)


def _remember_lines(ctx: RunContext, req, quotes: list, by_i: dict) -> None:
    mine = {"run": req.run_id, "asset": quotes[0].asset_id, "spans": [
        [by_i[q.line_ids[0]].start_ms, by_i[q.line_ids[-1]].end_ms, q.role] for q in quotes]}
    with _used_lock:
        earlier = [v for v in _used(ctx, req.product.name) if v["run"] != req.run_id]
        ctx.store.put_cached(f"used-{req.product.name}", {"videos": [mine, *earlier][:MAX_REMEMBERED]})


def _unlike_earlier(ctx: RunContext, req, inp: SelectInput, rows: list[dict]) -> tuple[SelectInput, SelectInput]:
    """(the question without the lines the product's last videos used, the one without their openings only). The
    first while enough is left to choose from (three times the shortest length, of what the knowledge base calls
    usable when it knows this replay); otherwise both are the second."""
    earlier = [v for v in _used(ctx, req.product.name) if v["run"] != req.run_id and v["asset"] == inp.asset_id]
    if not earlier:
        return inp, inp
    # its own question: never the answer an earlier run of the product got
    inp = inp.model_copy(update={"take": 10 + int(content_hash(req.run_id)[:8], 16)})

    def without(roles):
        spans = [(a, b) for v in earlier for a, b, role in v["spans"] if role in roles]
        return [c for c in inp.clauses if not any(c.start_ms < b and a < c.end_ms for a, b in spans)]

    good = [(r["start_ms"], r["end_ms"]) for r in rows if r.get("usage") in ("as_is", "voice_only")]
    def question(roles):
        left = without(roles)
        usable = [c for c in left if not good or any(c.start_ms < b and a < c.end_ms for a, b in good)]
        enough = sum(c.end_ms - c.start_ms for c in usable) >= inp.rules.target_ms[0] * 3
        return inp.model_copy(update={"clauses": left}) if enough else None

    # the same opening again is the same video again: without it whatever is left
    wide = question(("opening",)) or inp.model_copy(update={"clauses": without(("opening",)) or inp.clauses})
    return question(("opening", "middle", "ending")) or wide, wide


def _get_ready(ctx: RunContext) -> None:
    """Load the listening check's recognizer while the script is being written."""
    ready = getattr(ctx.asr, "prepare_listening", None)
    if ready:
        ready()


def select_quotes(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """7. 脚本生成 Agent (slice task): pick the anchor's own clauses, checked by code."""
    ctx = runtime.context
    req = request(ctx, state)
    clauses = load(ctx, state, "clauses", Transcript)
    tags = load(ctx, state, "frame_tags", FrameTags).tags if state.get("frame_tags") else []
    r = ctx.rules
    rows = _filed_sentences(ctx, req.product.name, clauses.asset_id)
    if state.get("blocks") and (kept := load(ctx, state, "blocks", ProductBlocks).blocks):
        rows = [r for r in rows if in_blocks(r["start_ms"], r["end_ms"], kept)]  # only where this run's blocks are
    if (thin := _too_thin_to_try(ctx, state, req, rows)) is not None:
        return thin
    inp = SelectInput(
        product=req.product, asset_id=clauses.asset_id, clauses=clauses.lines, tags=tags,
        rules=QuoteRules(target_ms=req.options.target_ms, focus=req.options.focus,
                         hook_style=req.options.hook_style, hook_keywords=req.options.hook_keywords,
                         must_mention=req.options.must_mention, opening_connectives=r.opening_connectives,
                         hesitations=r.hesitations, claim_terms=r.claim_terms, min_quote_ms=r.min_quote_ms,
                         max_quotes=r.max_quotes, max_support=r.max_support_points, max_per_point=r.max_per_point,
                         live_room_phrases=r.live_room_phrases + r.chat_phrases, list_markers=r.list_markers,
                         opening_hedges=r.opening_hedges, undercuts=r.undercuts, min_ending_ms=r.min_ending_ms,
                         max_quote_ms=r.max_quote_ms, deictic=r.deictic, banned_words=r.banned_words,
                         banned_word_exceptions=r.banned_word_exceptions, order_talk=r.order_talk),
        reference_hooks=[RefHook(**h) for h in ctx.cases.hooks(  # what it is and its points: its 款名 means nothing there
            req.product.category, "，".join([req.product.category, *req.options.focus, *req.product.selling_points]),
            req.options.hook_style)],
        rework_notes=rework_notes(ctx, state, "content"),
        **_from_library(ctx, req.product, clauses, rows),
    )
    stuck = {c.i for c in clauses.lines if any(a <= (c.start_ms + c.end_ms) // 2 <= b
                                               for a, b in uncuttable(ctx, clauses.asset_id))}
    if stuck and not (ctx.rules.finish and ctx.limits.versions > 1):  # found out by this run or an earlier one
        inp = inp.model_copy(update={"risky": inp.risky | dict.fromkeys(stuck, "剪不干净")})
    clean = _clean(ctx, clauses)  # where she really stops: only there can a quote be cut
    if clean:
        inp = inp.model_copy(update={"pause_before": sorted(clean[0]), "pause_after": sorted(clean[1])})
    wide = inp  # what a last attempt may choose from
    if req.options.different:
        inp, wide = _unlike_earlier(ctx, req, inp, rows)
    agent = SelectQuotesAgent()
    rework_agent = SelectQuotesAgent()
    rework_agent.max_attempts = 1  # a re-pick gets one call; the better of the two picks goes on
    # a rework tries her stretches again without what the review flagged (when it can say which words those are)
    flagged = flagged_clauses(ctx, state, clauses) if inp.rework_notes else {}
    taken, take_entries, take_flags = (_from_takes(ctx, req, clauses, inp.model_copy(update={"risky": inp.risky | flagged}),
                                                   rows, clean)
                                       if ctx.rules.finish and rows and (flagged or not inp.rework_notes)
                                       and not req.options.different else (None, [], []))
    if flagged:
        take_flags = [f"takes_without_flagged:{len(flagged)}", *take_flags]
    chosen = taken or (_best_of(ctx, req, clauses, inp.model_copy(update={"rework_notes": []}), rows, clean, rework_agent,
                                stuck) if ctx.rules.finish and ctx.limits.versions > 1 else None)
    if chosen:
        chosen = (*chosen[:4], take_entries + chosen[4], take_flags + chosen[5])
    if chosen:
        result, spare, entries, flags = chosen[0], None, chosen[4], chosen[5]
    else:
        result, spare, entries, flags = _pick(ctx, inp, rows, agent, rework_agent,
                                              use_shortlist=not state.get("time_hint"))
        entries, flags = take_entries + entries, take_flags + flags
    quotes = chosen[1] if chosen else to_quotes(inp, result.output)
    # Check the lines for compliance now, while they are only lines: a content problem found here
    # costs one more pick, not a pick plus a storyboard and a footage match (it used to be found
    # only after both). The selling-point match and the storyboard for the same lines run meanwhile
    # (prefetch_plan), so storyboard finds both cached when the lines pass. A rework that
    # auto_review asked for is checked once.
    rounds = 0 if inp.rework_notes else ctx.limits.review_rounds  # 0: check once (drop lines, no re-pick)
    best = None
    idea = None  # the opening title, if there is one
    if ctx.rules.finish:
        if chosen:
            quotes, more, notes = chosen[1], [], chosen[3]
        else:
            quotes, _, more, notes = _polish(ctx, req, clauses, quotes, inp.risky, clean)
        entries += more
        flags += notes
        wrong = _wrong(notes)
        # falls short: the other pick (it is there already), and only then a better one is asked for
        for other in ([spare] if spare else []) + [None]:
            if not wrong or inp.rework_notes or (other is None and spare and _worth(notes) >= (0, GOOD_ENOUGH_HOOK)):
                break
            try:
                near = next(iter(sessions(wide, rows, 1)), None)
                again = other.result() if other else rework_agent.run_cached((_only(wide, near) if near else wide).model_copy(update={"rework_notes": [
                    PICK_AGAIN[n.partition(":")[0]].format(n.partition(":")[2]) for n in wrong]}), ctx.models, ctx.store)
                q2, _, more, notes2 = _polish(ctx, req, clauses, to_quotes(wide, again.output), inp.risky, clean)
                entries += [trace("select_quotes", again), *more]
                if _worth(notes2) > _worth(notes):
                    quotes, result = q2, again
                    flags = [f for f in flags if f not in notes] + notes2
                    notes, wrong = notes2, _wrong(notes2)
            except Exception as e:  # noqa: BLE001  the first pick stands
                if not isinstance(e, AgentFailed) and other is None:
                    raise
                flags.append(f"select_quotes_rework_failed:{e}")
        if not chosen and ctx.limits.versions > 1:  # made the old way (too little in one sitting): read all the same
            quotes, entry, more = _final_review(ctx, req, clauses, quotes)
            entries += [entry] if entry else []
            flags += more
    if ctx.rules.finish:  # the editors' opening: before the checks, which then see it. On a rework too: a narration
        # re-picked after the review opened on the long 「两种穿法」 line again (人间晚秋, 2026-12-09)
        quotes, more_entries, more_flags = hook_front(ctx, req, clauses, inp, rows, clean, quotes)
        entries += more_entries
        flags += more_flags
    if ctx.rules.finish and not inp.rework_notes:
        quotes, more_entries, more_flags = tighten_middle(ctx, req, clauses, inp, rows, clean, quotes)
        entries += more_entries
        flags += more_flags
        quotes, more_entries, more_flags = close_end(ctx, req, clauses, inp, rows, clean, quotes, flags)
        entries += more_entries
        flags += more_flags
    if ctx.rules.finish:  # before the checks, captions and title: they see the final words
        quotes, trimmed = trim_room_tails(quotes, {c.i: c for c in clauses.lines},
                                          [*r.live_room_phrases, *r.chat_phrases, *ROOM_CALLS], clean)
        flags += [f"room_tail_trimmed:{t}" for t in trimmed]
    # Not `with`: leaving it would wait for every prefetch, also those of picks the check rejected
    # (their storyboard took up to a minute and nobody needs it; 2026-11-28 benchmark).
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        for n in range(rounds + 1):
            prefetch = pool.submit(prefetch_plan, ctx, state, req, quotes.quotes)
            captions = pool.submit(_proofread, ctx, req, quotes.quotes, {c.i: c for c in clauses.lines})  # 字幕校对, also meanwhile
            answer = None
            try:
                question = quote_input(req.product, quotes.quotes)
                about_title = (pool.submit(_make_title, ctx, req, quotes.quotes)  # from the final words, meanwhile
                               if ctx.rules.finish and ctx.limits.hook_title
                               and not _passed_over(ctx, state, req, quotes, clauses) else None)
                checked = ComplianceAgent().run_cached(question, ctx.models, ctx.store)
                answer = checked.output
                entries.append(trace("select_quotes", checked))
                if about_title:
                    idea, more = about_title.result()
                    entries += more
            except AgentFailed as e:
                flags.append(f"compliance_model_unavailable:{e}")
            fixed, caption_entries = captions.result()
            entries += caption_entries
            fixes = [f for f in answer.findings if f.severity == "fix"] if answer else []
            if best is None or len(fixes) < best[0]:
                best = (len(fixes), quotes, answer, result, fixed, prefetch)
            if answer is None or not fixes or n == rounds:
                break
            shorter = _without(inp, clauses.lines, quotes, answer, {f.seq for f in fixes})
            if not shorter and not ctx.limits.repick_flagged_lines:  # to the reviewer, as a finding
                break
            if shorter:
                # only middle lines are flagged and the cut is long enough without them: drop them,
                # no second pick (a re-pick took 40-120 s and rarely fixed it, 2026-11-28)
                quotes, answer = shorter
                flags.append("select_quotes:flagged_lines_dropped")
                prefetch = pool.submit(prefetch_plan, ctx, state, req, quotes.quotes)
                best = (0, quotes, answer, result, fixed, prefetch)
                break
            text = {q.seq: q.text for q in quotes.quotes}
            notes = [f"「{text[f.seq]}」：{f.detail}" + (f"（建议：{f.suggestion}）" if f.suggestion else "")
                     for f in fixes]
            redo = inp.model_copy(update={"rework_notes": notes})
            try:
                result = rework_agent.run_cached(redo, ctx.models, ctx.store)
            except AgentFailed as e:  # the first pick still stands
                flags.append(f"select_quotes_rework_failed:{e}")
                break
            quotes = to_quotes(redo, result.output)
            entries.append(trace("select_quotes", result))
        # the kept pick's storyboard: wait for it, or storyboard would ask the model a second time
        entries += [trace("storyboard", r) for r in best[5].result()]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    _, quotes, answer, result, fixed, _ = best
    if req.options.different and (same := _share_used(ctx, req, quotes.quotes, {c.i: c for c in clauses.lines})) > SAME:
        flags.append(f"same_as_earlier:{same:.0%}")
    _remember_lines(ctx, req, quotes.quotes, {c.i: c for c in clauses.lines})
    flags += warning_flags("select_quotes", result)  # of the pick that goes on
    if idea and idea.line not in {q.text for q in quotes.quotes}:
        idea = None  # the line it stands on was left out since
    if idea:
        quotes = quotes.model_copy(update={"title": "\n".join(idea.rows), "title_style": idea.style,
                                           "title_accent": idea.accent, "title_look": idea.look})
    flags.append(f"title:{idea.style}" if idea else "title:none")
    out = {"quotes": ctx.store.put("quotes", quotes),
            "quotes_vetted": ctx.store.put("vetted", vetted(quotes.quotes, answer)) if answer else None,
            "proofread": ctx.store.put("proofread", fixed) if fixed and (fixed.captions or fixed.cues or fixed.halves) else None,
            "trace": entries, "flags": list(dict.fromkeys(flags)), "next_replay": False}
    return _or_next_replay(ctx, state, req, quotes, {c.i: c for c in clauses.lines}, out)


GOOD_ENOUGH_HOOK = 3  # of two picks, the better opening: below this a third is asked for


def _wrong(notes: list[str]) -> list[str]:
    return [n for n in notes if n.startswith(("weak_hook", "polish_short", "polish_not"))]


def _worth(notes: list[str]) -> tuple[int, int]:
    """Fewer problems, then the stronger opening. A polish that failed altogether comes last."""
    hook = next((int(n.split(":")[1][0]) for n in notes if n.startswith("weak_hook")), 5)
    hard = [n for n in _wrong(notes) if not n.startswith("weak_hook")]
    return -len(hard) - 5 * any(n.startswith("polish_failed") for n in notes), hook


LOOKS = ("slant", "bold", "stack", "wide")  # how a title is drawn, in turn


class _Title(NamedTuple):
    style: str
    rows: list[str]
    accent: str
    line: str  # the spoken line it stands on
    look: str


def _make_title(ctx: RunContext, req, quotes: list) -> tuple:
    """(the opening title or None, trace entries): written on the final words, judged by another, checked for
    compliance. Anything short of a strong hook on a real selling point is no title."""
    r, entries = ctx.rules, []
    lines = [TitleLine(seq=q.seq, text=q.text) for q in quotes]
    recent = [x for x in _recent_titles(ctx) if x.get("run") != req.run_id]
    inp = TitleInput(product=req.product, lines=lines, recent=[f"{x['style']}|{x['text']}" for x in recent][:8],
                     banned_words=r.banned_words, banned_word_exceptions=r.banned_word_exceptions, claim_terms=r.claim_terms,
                     order_talk=r.order_talk)
    try:
        wrote = _again(lambda: TitleAgent().run_cached(inp, ctx.models, ctx.store))
        ideas = wrote.output.titles
        entries.append(trace("select_quotes", wrote))
        if not ideas:
            return None, entries
        judged = _again(lambda: TitleJudgeAgent().run_cached(TitleJudgeInput(
            product=req.product, lines=lines, titles=[NumberedTitle(n=k, text=x.text) for k, x in enumerate(ideas, 1)]),
            ctx.models, ctx.store))
        entries.append(trace("select_quotes", judged))
        best = chosen_title(ideas, judged.output)
        if best is None:
            return None, entries
        question = quote_input(req.product, quotes).model_copy(update={"shots": [
            ReviewShot(seq=TITLE_SEQ, purpose="hook", line=best.text, caption=best.text)]})
        checked = _again(lambda: ComplianceAgent().run_cached(question, ctx.models, ctx.store))
        entries.append(trace("select_quotes", checked))
        if any(f.severity == "fix" for f in checked.output.findings):
            return None, entries
    except Exception:  # noqa: BLE001  a video without a title is fine
        return None, entries
    with _used_lock:
        recent = [x for x in _recent_titles(ctx) if x.get("run") != req.run_id]
        used = [x.get("look") for x in recent[:len(LOOKS) - 1]]
        look = next((k for k in LOOKS if k not in used and (k != "stack" or len(best.rows) == 2)), "bold")
        ctx.store.put_cached(TITLES_KEY, {"titles": [{"product": req.product.name, "run": req.run_id, "style": best.style,
                                                      "text": best.text, "look": look}, *recent][:12]})
    return _Title(best.style, best.rows, best.accent, next(x.text for x in lines if x.seq == best.seq), look), entries


THIN_FOR_S = 7 * 86400


def thin_key(product: str, asset_id: str) -> str:
    return "thin-" + content_hash([product, asset_id])


def _best_of(ctx: RunContext, req, clauses: Transcript, inp: SelectInput, rows: list[dict], clean, one_attempt, stuck=frozenset()):
    """(pick, narration, titles, notes, trace entries, flags): several complete narrations, the best by 旁白评审; None
    when none could be made (then one is made the old way)."""
    sat = sessions(inp, rows, ctx.limits.versions)
    if not sat:
        return None
    asks = [_only(inp, s).model_copy(update={"take": inp.take + k}) for k in range(ctx.limits.versions) for s in sat]
    asks = asks[:ctx.limits.versions]

    endings = _endings(inp, clauses, rows, clean) if ctx.limits.phrases and clean is not None else []
    if ctx.limits.phrases and clean is not None and (wide := _wide(inp, clauses, rows, clean)):
        asks.append(wide)

    def make(ask):
        try:
            if ctx.limits.phrases and clean is not None:
                return _cut(ctx, req, clauses, ask, clean, stuck, endings=endings)
            pick = one_attempt.run_cached(ask, ctx.models, ctx.store)
            narration, *rest = _polish(ctx, req, clauses, to_quotes(ask, pick.output), inp.risky, clean)
            return pick, _clean_sounding(ctx, clauses, narration), *rest
        except Exception:  # noqa: BLE001  the others may do
            return None

    with ThreadPoolExecutor(max_workers=len(asks)) as pool:
        both = [(m, a) for m, a in zip(pool.map(make, asks), asks, strict=True) if m]
    made = [m for m, _ in both]
    entries = [x for pick, _, _, more, _ in made for x in (trace("select_quotes", pick), *more)]
    good = [m for m in made if m[1].polished and not any(n.startswith(("polish_short", "polish_not", "polish_failed"))
                                                          for n in m[4])]
    if not good:
        return None
    asks_of = [a for m, a in both if any(m is g for g in good)]
    by_i = {c.i: c for c in clauses.lines}

    clear = getattr(ctx.frames, "clear", None)
    quiet = getattr(ctx.asr, "quietest", None)

    def is_clear(ids) -> bool:
        return not clear or clear(clauses.asset_id, cut_points(by_i, list(ids), ctx.rules, quiet, clauses.asset_id)[0])

    refused: list[str] = []

    def line(seq, ids):
        return VersionLine(seq=seq, picture=seen_clear.get(tuple(ids), True), clauses=[Clause(
            i=i, text=by_i[i].text, s=round((by_i[i].end_ms - by_i[i].start_ms) / 1000, 1), start=i not in stuck and (clean is None or i in clean[0]),
            end=i not in stuck and (clean is None or i in clean[1])) for i in ids])

    # a cut list opens on its own passage's strongest phrase, as the published videos do
    openings = [] if ctx.limits.phrases and clean is not None else _openings(ctx, inp, clauses, rows, clean)
    todo = list(dict.fromkeys([tuple(q.line_ids) for m in good for q in m[1].quotes] + [tuple(ids) for ids, _ in openings]))
    with ThreadPoolExecutor(max_workers=6) as pool:  # how each line starts to look: only a clear one may open
        seen_clear = dict(zip(todo, pool.map(is_clear, todo), strict=True))
    # the judge may only use one version's lines: when every version came out short, the longest is what there is
    # (2026-12-02: with the 35 s videos, 奶芙蜜桃's judge failed; versions all too short is the likely reason)
    longest = max(sum(by_i[i].end_ms - by_i[i].start_ms for q in m[1].quotes for i in q.line_ids) for m in good)
    seconds = (min(enough_ms(ctx, req), longest * 0.97) / 1000, most_ms(ctx, req) / 1000)
    question = JudgeInput(product=req.product, seconds=seconds, versions=[
        Version(n=k, lines=[line(q.seq, q.line_ids) for q in m[1].quotes]) for k, m in enumerate(good, 1)],
        openings=[line(k, ids) for k, (ids, _) in enumerate(openings, 1)])
    flags = [f"versions:{len(good)}/{len(asks)}"]
    for round_ in (1, 2):  # the final review may send it back once
        judged_ok = False
        try:
            judged = _again(lambda q=question: JudgeAgent().run_cached(q, ctx.models, ctx.store))
        except Exception as e:  # noqa: BLE001
            flags.append(f"judge_unavailable:{type(e).__name__} {str(e)[:160]}")
            pick, quotes, titles, _, notes = good[0]
        else:
            judged_ok = True
            entries.append(trace("select_quotes", judged))
            out = judged.output
            pick, quotes, titles, _, notes = good[out.best - 1]
            s = next(x for x in out.scores if x.n == out.best)
            flags.append(f"judged:hook{s.hook} clear{s.clear} flow{s.flow} sell{s.sell} ending{s.ending}")
            source = {("version", q.seq): q for q in quotes.quotes}
            made = []
            for n, c in enumerate(out.edit, 1):
                base = source.get((c.source, c.seq), quotes.quotes[0])
                ids = list(range(c.first, c.last + 1))
                made.append(base.model_copy(update={
                    "seq": n, "line_ids": ids, "text": "".join(by_i[i].text for i in ids),
                    "role": "opening" if n == 1 else "ending" if n == len(out.edit) else "middle",
                    "point": base.point if c.source == "version" else "开头"}))
            quotes = quotes.model_copy(update={"quotes": made})
            notes = [x for x in notes if not x.startswith(("weak_hook", "polish_"))]  # it is another narration now
        quotes, entry, more, rough = _review_and_listen(ctx, req, clauses, quotes)  # side by side
        entries += [entry] if entry else []
        mended: list[str] = []
        if ctx.limits.phrases and clean is not None and rough:
            quotes, mended, rough = _mend(ctx, req, clauses, quotes, rough, clean, stuck)
            if mended and not rough:  # a line was trimmed: read once more, as a viewer hears it
                quotes, entry, more = _final_review(ctx, req, clauses, quotes)
                entries += [entry] if entry else []
            more = [*more, *mended]
        if ctx.limits.phrases and clean is not None and rough:  # what code could not mend: cut again
            best = out.best - 1 if judged_ok else 0
            quotes, more = _cut_again(ctx, req, clauses, asks_of[best], clean, stuck, quotes, rough, refused,
                                       endings)
            more = [*mended, *more]
            break
        if rough and round_ < 2:
            more = [*more, *(f"narration:{q.text[:14]}：剪出来声音不干净" for q in quotes.quotes if q.seq in rough)]
        elif rough:
            quotes = _leave_out(ctx, req, clauses, quotes, list(rough))
        if not any(f.startswith("narration:") for f in more) or round_ == 2:
            break
        refused += [f.partition(":")[2] for f in more]
        question = question.model_copy(update={"refused": refused})
    return pick, quotes, titles, notes, entries, flags + more


CUT_AGAIN = 4


def _cut_again(ctx: RunContext, req, clauses: Transcript, ask: SelectInput, clean, stuck, quotes, rough: dict, refused: list,
               endings=()) -> tuple:
    """(narration, flags): the same passage cut again without the places where no clean cut could be made, until every
    line sounds right as it would be cut; the last try as it is otherwise (the quality check then refuses it)."""
    stuck, refused, more = set(stuck), list(refused), []
    for n in range(CUT_AGAIN):
        for q in quotes.quotes:
            note = rough.get(q.seq, "")
            if note:
                stuck |= {q.line_ids[0]} if "开头" in note else {q.line_ids[-1]} if "结尾" in note else set()
                refused.append(f"{q.text[:14]}：{note or '声音不干净'}")
        try:
            quotes = _cut(ctx, req, clauses, ask, clean, frozenset(stuck), refused, endings)[1]
        except Exception as e:  # noqa: BLE001
            return _leave_out(ctx, req, clauses, quotes, list(rough)), [f"cut_again_failed:{type(e).__name__} {str(e)[:120]}"]
        quotes, _, more = _final_review(ctx, req, clauses, quotes)
        rough = _rough(ctx, clauses, quotes)
        if not rough and not any(f.startswith("narration:") for f in more):
            return quotes, [*more, f"cut_again:{n + 1}"]
        refused += [f.partition(":")[2] for f in more if f.startswith("narration:")]
    return _leave_out(ctx, req, clauses, quotes, list(rough)), [*more, f"cut_again:{CUT_AGAIN}"]


def _review_and_listen(ctx: RunContext, req, clauses: Transcript, quotes) -> tuple:
    """(narration as _final_review leaves it, trace entry, flags, {line: what is wrong} as _rough hears it): the two
    at once, one a model call and one the GPU (one after the other they took 25-35 s, 2026-12-02)."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(_final_review, ctx, req, clauses, quotes)
        heard = pool.submit(_rough, ctx, clauses, quotes)
        (kept, entry, more), rough = read.result(), heard.result()
    by_ids = {tuple(q.line_ids): rough[q.seq] for q in quotes.quotes if q.seq in rough}
    return kept, entry, more, {q.seq: by_ids[tuple(q.line_ids)] for q in kept.quotes if tuple(q.line_ids) in by_ids}


def _mend(ctx: RunContext, req, clauses: Transcript, quotes, rough: dict, clean, stuck) -> tuple:
    """(narration, flags, {line: what is still wrong}): the lines that start or end inside a word trimmed to the
    nearest clause where she really stops, and heard again; the ones that can't be, left out while the video stays
    long enough. Each line that sounded wrong used to cost a whole new cut of the passage, a model call, a review and
    another listening, about 50 s a round and up to four rounds (2026-12-02: 人间晚秋 and 寒屿清川, two rounds each)."""
    by_i = {c.i: c for c in clauses.lines}
    starts, ends = clean[0] - set(stuck), clean[1] - set(stuck)
    trimmed, drop = {}, []
    for q in quotes.quotes:
        if q.seq not in rough:
            continue
        note, ids = rough[q.seq], list(q.line_ids)
        if "开头" in note:
            ids = ids[1:]
            while ids and ids[0] not in starts:
                ids = ids[1:]
        if "结尾" in note:
            ids = ids[:-1]
            while ids and ids[-1] not in ends:
                ids = ids[:-1]
        long_enough = ids and by_i[ids[-1]].end_ms - by_i[ids[0]].start_ms >= ctx.rules.min_quote_ms
        if ("开头" in note or "结尾" in note) and long_enough:
            trimmed[q.seq] = ids
        else:
            drop.append(q.seq)
    mended = quotes.model_copy(update={"quotes": [
        q.model_copy(update={"line_ids": trimmed[q.seq], "text": "".join(by_i[i].text for i in trimmed[q.seq])})
        if q.seq in trimmed else q for q in quotes.quotes]})
    if trimmed:
        quiet = getattr(ctx.asr, "quietest", None)
        heard = listen_to(ctx, [(q.seq, q.asset_id, cut_points(by_i, q.line_ids, ctx.rules, quiet, q.asset_id), q.text)
                                for q in mended.quotes if q.seq in trimmed])
        drop += [seq for seq, r in heard.items() if r["status"] in NOT_CLEAN]
    left = {tuple(q.line_ids): rough[q.seq] for q in mended.quotes if q.seq in drop}
    kept = _leave_out(ctx, req, clauses, mended, drop)
    still = {q.seq: left[tuple(q.line_ids)] for q in kept.quotes if tuple(q.line_ids) in left}
    gone = len(mended.quotes) - len(kept.quotes)
    return kept, [f"mended:trimmed{len(trimmed)}:dropped{gone}"] if trimmed or gone else [], still


def _rough(ctx: RunContext, clauses: Transcript, quotes) -> dict[int, str]:
    """{line: what is wrong} for the lines that don't sound like their words as cut."""
    by_i, quiet = {c.i: c for c in clauses.lines}, getattr(ctx.asr, "quietest", None)
    heard = listen_to(ctx, [(q.seq, q.asset_id, cut_points(by_i, q.line_ids, ctx.rules, quiet, q.asset_id), q.text)
                            for q in quotes.quotes])
    return {seq: r["note"] or "听不清" for seq, r in heard.items() if r["status"] in NOT_CLEAN}


def _final_review(ctx: RunContext, req, clauses: Transcript, quotes) -> tuple:
    """(the narration without the lines that may not stay, trace entry, flags): read once, as a viewer hears it. What
    is left wrong and can't be dropped is said so: a `narration:` flag, which the quality check refuses.

    Dropping a line changes what the next one follows from (a 「所以」 whose reason was just dropped), so after a drop
    the shorter narration is read once more, for that only (2026-12-03: every line must follow from the one before)."""
    def review(q):
        ask = ReviewInput(product=req.product, lines=[FinalLine(seq=x.seq, text=x.text) for x in q.quotes])
        return _again(lambda: ReviewAgent().run_cached(ask, ctx.models, ctx.store))

    try:
        got = review(quotes)
    except Exception as e:  # noqa: BLE001
        return quotes, None, [f"narration_unreviewed:{type(e).__name__}"]
    # a weak first line (hook, v5) is for the one-stretch narration to act on; here, cutting the opening line out left
    # 人间晚秋 too short and sent it through three other replays (2026-12-03)
    wrong = {x.seq: x for x in got.output.lines if not x.ok and x.kind != "hook"}
    kept = _leave_out(ctx, req, clauses, quotes, list(wrong))
    text = {q.text for q in kept.quotes}
    left = [f"narration:{q.text[:14]}：{wrong[q.seq].kind} {wrong[q.seq].why}" for q in quotes.quotes
            if q.seq in wrong and q.text in text]
    if len(kept.quotes) < len(quotes.quotes):
        try:
            again = review(kept)
        except Exception:  # noqa: BLE001  the first reading stands
            return kept, trace("select_quotes", got), left
        by_seq = {q.seq: q for q in kept.quotes}
        new = [f"narration:{by_seq[x.seq].text[:14]}：jump {x.why}" for x in again.output.lines
               if not x.ok and x.kind == "jump" and x.seq in by_seq]
        left += [f for f in new if f not in left]
    return kept, trace("select_quotes", got), left


def _leave_out(ctx: RunContext, req, clauses: Transcript, quotes, cut: list[int]):
    """Without these lines, the shortest first, while the video stays long enough."""
    by_i = {c.i: c for c in clauses.lines}

    def ms(q):
        return by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms

    kept = list(quotes.quotes)
    for q in sorted((q for q in quotes.quotes if q.seq in cut), key=ms):
        left = [x for x in kept if x is not q]
        if len(left) >= 2 and sum(map(ms, left)) >= enough_ms(ctx, req):
            kept = left
    roles = ["opening", *["middle"] * (len(kept) - 2), "ending"] if len(kept) > 1 else ["opening"]
    return quotes.model_copy(update={"quotes": [q.model_copy(update={"seq": n, "role": r})
                                                for n, (q, r) in enumerate(zip(kept, roles, strict=True), 1)]})


def _cut(ctx: RunContext, req, clauses: Transcript, ask: SelectInput, clean, stuck, refused=(), endings=()):
    """One passage → (cut list, narration, None, trace entries, notes), as `make` returns it. `endings`: lines from
    elsewhere in the replay it may close on instead, as the editors sometimes do (docs/EDIT_STUDY.md 六)."""
    by_i = {c.i: c for c in ask.clauses}
    whole = {c.i: c for c in clauses.lines}
    mine = set(by_i)
    closing = [(ids, text) for ids, text in endings if not mine & set(ids) and not set(stuck) & set(ids)][:MAX_ENDINGS]
    seconds = (enough_ms(ctx, req) / 1000, most_ms(ctx, req) / 1000)
    inp = CutInput(product=req.product, refused=list(refused), seconds=seconds, phrases=[
        Phrase(i=c.i, text=c.text, s=round((c.end_ms - c.start_ms) / 1000, 1), start=c.i in clean[0] and c.i not in stuck,
               end=c.i in clean[1] and c.i not in stuck) for c in ask.clauses], endings=[
        Ending(n=k, text=text, s=round((whole[ids[-1]].end_ms - whole[ids[0]].start_ms) / 1000, 1))
        for k, (ids, text) in enumerate(closing, 1)],
        not_at_end=[*ctx.rules.live_room_phrases, *ctx.rules.chat_phrases, *ROOM_CALLS],
        not_at_start=[*ctx.rules.opening_connectives, *ctx.rules.opening_hedges, *OPENING_FILLERS])
    got = _again(lambda: CutAgent().run_cached(inp, ctx.models, ctx.store))
    made: list = []
    for c in got.output.cuts:
        ids = list(range(c.first, c.last + 1))
        if made and made[-1].line_ids[-1] + 1 == ids[0]:  # runs straight on: one piece of sound
            ids = [*made.pop().line_ids, *ids]
        made.append(Quote(seq=len(made) + 1, asset_id=clauses.asset_id, line_ids=ids, text="".join(by_i[i].text for i in ids),
                          role="middle", point=c.fact or "卖点"))
    if got.output.ending:
        ids, text = closing[got.output.ending - 1]
        made.append(Quote(seq=len(made) + 1, asset_id=clauses.asset_id, line_ids=list(ids), text=text, role="ending",
                          point="结尾"))
    made = _at_pauses(made, whole, clean, stuck)
    made = [q.model_copy(update={"seq": n + 1, "role": "opening" if n == 0 else "ending" if n == len(made) - 1 else "middle"})
            for n, q in enumerate(made)]
    return got, QuoteList(product=req.product.name, quotes=made, polished=True), None, [], []


ROOM_CALLS = ("人手一件", "准备好", "来来来", "姐妹们冲", "赶紧拍", "抓紧", "带一件走", "今天带一件")  # 2026-12-03: 「…所有女生人手一件」 closed a line
OPENING_FILLERS = ("你就是", "你比如说", "比如说", "你像", "你看啊", "我跟你说")  # 「你就是底下你比如说…」 opened a video
LINE_MS = 8000  # a continuous piece longer than this is said in several lines, split where a sentence ends
SENTENCE_GAP_MS = 450  # a pause this long between clauses: one sentence ended (shorter: she breathes inside one;
                       # split there, 「这种 / 睫毛纱」 was heard as two half sentences, 2026-12-02)


def _at_pauses(quotes: list, whole: dict, clean, stuck) -> list:
    """The narration with every piece longer than LINE_MS split into lines where a sentence ends inside it (she stops
    for SENTENCE_GAP_MS between two clauses): the sound runs on unbroken, and each line gets its own pictures and captions. Since
    2026-12-02 a cut keeps whole sentences in her order, so one piece may run 20 s; a shot holds at most 12 pictures."""
    starts, ends = clean[0] - set(stuck), clean[1] - set(stuck)
    out = []
    for q in quotes:
        ids, cur = list(q.line_ids), []
        for n, i in enumerate(ids):
            cur.append(i)
            nxt = ids[n + 1] if n + 1 < len(ids) else None
            long = whole[i].end_ms - whole[cur[0]].start_ms >= LINE_MS
            rest = whole[ids[-1]].end_ms - whole[nxt].start_ms if nxt is not None else 0
            gap = whole[nxt].start_ms - whole[i].end_ms if nxt is not None else 0
            if (nxt is not None and long and rest >= 1500 and i in ends and nxt in starts and nxt == i + 1
                    and gap >= SENTENCE_GAP_MS):
                out.append(q.model_copy(update={"line_ids": cur, "text": "".join(whole[k].text for k in cur)}))
                cur = []
        if cur:
            out.append(q.model_copy(update={"line_ids": cur, "text": "".join(whole[k].text for k in cur)}))
    return out


def _clean_sounding(ctx: RunContext, clauses: Transcript, quotes):
    """The narration without the lines that don't sound like their words as cut: listened to now, while the other
    versions are still being written, rather than after the video is built (then everything was made again)."""
    by_i = {c.i: c for c in clauses.lines}
    quiet = getattr(ctx.asr, "quietest", None)
    lines = [(q.seq, q.asset_id, cut_points(by_i, q.line_ids, ctx.rules, quiet, q.asset_id), q.text) for q in quotes.quotes]
    heard = listen_to(ctx, lines)
    good = [q for q in quotes.quotes if heard.get(q.seq, {}).get("status") not in NOT_CLEAN]
    return quotes.model_copy(update={"quotes": good}) if len(good) >= 2 else quotes


MAX_OPENINGS = 24
MAX_ENDINGS = 16
ENDING_MS = (800, 5000)


def _endings(inp: SelectInput, clauses: Transcript, rows: list[dict], clean) -> list[tuple[list[int], str]]:
    """Lines of this replay that could close the video: whole sentences of 0.8-5 s about this product, the product in
    view, cut cleanly at both ends. Short ones first: the published endings are one or two short phrases."""
    return [(ids, text) for _, ids, text, _ in sorted(_whole(inp, clauses, rows, clean, ENDING_MS), key=lambda x: x[0])]


WIDE_MS = (800, 6000)
WIDE_MOST = 40


def _wide(inp: SelectInput, clauses: Transcript, rows: list[dict], clean) -> SelectInput | None:
    """One more passage to cut from: the best whole sentences about the product from anywhere in the replay, in the
    order she said them. Where she talks about it chattily everywhere, no one sitting has enough clean, informative
    lines (2026-12-02, 红蔷迷梦); the judge weighs it against the sittings, flow included."""
    found = _whole(inp, clauses, rows, clean, WIDE_MS)
    found = sorted(found, key=lambda x: (x[3].get("voice") == "good", x[3].get("picture") == "good"), reverse=True)
    ids = {i for _, got, _, _ in found[:WIDE_MOST] for i in got}
    lines = [c for c in inp.clauses if c.i in ids]
    return _only(inp, lines) if len(found) >= 6 else None


def _whole(inp: SelectInput, clauses: Transcript, rows: list[dict], clean, span) -> list[tuple]:
    """(ms, clause ids, text, row) of the filed whole sentences about the product that can be used as they are and
    cut cleanly at both ends, `span` ms long."""
    r, out = inp.rules, []
    offered = {c.i for c in inp.clauses}
    by_i = {c.i: c for c in clauses.lines}
    for row in rows:
        if not row.get("complete") or row.get("usage") != "as_is" or row.get("picture") == "bad":
            continue
        ids = [c.i for c in clauses.lines if min(c.end_ms, row["end_ms"]) - max(c.start_ms, row["start_ms"])
               > 0.6 * (c.end_ms - c.start_ms)]
        if not ids or any(i in inp.risky or i not in offered for i in ids) or ids != list(range(ids[0], ids[-1] + 1)):
            continue
        text, ms = "".join(by_i[i].text for i in ids), by_i[ids[-1]].end_ms - by_i[ids[0]].start_ms
        if not span[0] <= ms <= span[1] or ids[0] not in clean[0] or ids[-1] not in clean[1]:
            continue
        if any(w in text for w in r.banned_words):
            continue
        out.append((ms, ids, text, row))
    return out


def _openings(ctx: RunContext, inp: SelectInput, clauses: Transcript, rows: list[dict], clean) -> list[tuple[list[int], str]]:
    """Lines of this replay that could open the video: whole sentences, 1.2-5.5 s, the product in view, cut cleanly."""
    r, out = inp.rules, []
    offered = {c.i for c in inp.clauses}
    for row in sorted(rows, key=lambda x: (x.get("voice") == "good", x.get("picture") == "good"), reverse=True):
        if not row.get("complete") or row.get("usage") != "as_is" or row.get("picture") == "bad":
            continue
        ids = [c.i for c in clauses.lines if min(c.end_ms, row["end_ms"]) - max(c.start_ms, row["start_ms"])
               > 0.6 * (c.end_ms - c.start_ms)]
        if not ids or any(i in inp.risky or i not in offered for i in ids) or ids != list(range(ids[0], ids[-1] + 1)):
            continue
        by_i = {c.i: c for c in clauses.lines}
        text, ms = "".join(by_i[i].text for i in ids), by_i[ids[-1]].end_ms - by_i[ids[0]].start_ms
        if not 1200 <= ms <= 5500 or (clean and (ids[0] not in clean[0] or ids[-1] not in clean[1])):
            continue
        if any(w in text for w in r.banned_words):
            continue
        out.append((ids, text))
    return out[:MAX_OPENINGS]


def _clean(ctx: RunContext, clauses: Transcript) -> tuple[set[int], set[int]] | None:
    """(clauses a quote may start at, may end at), measured in the sound; None when that can't be done."""
    silent = _silences(ctx, clauses) if ctx.rules.finish else None
    return clean_clauses(clauses.lines, silent) if silent is not None else None


def _silences(ctx: RunContext, clauses: Transcript) -> list[tuple[int, int]] | None:
    """Where she stops speaking in these clauses' stretches of the replay; None when it can't be measured."""
    stops = getattr(ctx.asr, "stops", None)
    if not stops or not clauses.lines:
        return None
    try:
        ranges, cur = [], [clauses.lines[0].start_ms, clauses.lines[0].end_ms]
        for c in clauses.lines[1:]:
            if c.start_ms - cur[1] > 5000:
                ranges.append(cur)
                cur = [c.start_ms, c.end_ms]
            cur[1] = max(cur[1], c.end_ms)
        return stops(clauses.asset_id, [(max(0, a - 1000), b + 1000) for a, b in [*ranges, cur]])
    except Exception:  # noqa: BLE001
        return None


def least_used_first(ctx: RunContext, product: str, videos: list) -> list:
    """For another video of a product: the replays its last videos didn't come from, in pairs so that the richest
    still comes first."""
    earlier = [v["asset"] for v in _used(ctx, product)]
    return sorted(videos, key=lambda v: earlier.count(v.asset_id) // 2)


def thin_last(ctx: RunContext, product: str, videos: list) -> list:
    """The product's replays, those that lately gave too little for a video at the end (2026-12-01: 平川漫叙 spent
    75 s of every run finding that out again)."""
    def thin(v):
        known = ctx.store.get_cached(thin_key(product, v.asset_id))
        return bool(known and time.time() - known["at"] < THIN_FOR_S)

    return sorted(videos, key=thin)


def _too_thin_to_try(ctx: RunContext, state: RunState, req, rows: list[dict]) -> dict | None:
    """On to the next replay before any model call, when the knowledge base says this one has too little usable talk
    about the product for a video. 人间晚秋 paid a whole pick (10+ calls) on each of three replays to find out
    (replay_too_thin, 2026-12-04). Only with filed sentences to go by, and never on the last replay."""
    n = state.get("replay_n") or 0
    if (not ctx.rules.finish or not rows or state.get("time_hint") or state.get("plan") or req.options.different
            or n + 1 >= len(req.source_videos)):
        return None
    usable = sum(r["end_ms"] - r["start_ms"] for r in rows if r.get("usage") in ("as_is", "voice_only"))
    if usable >= enough_ms(ctx, req):
        return None
    return {"quotes": None, "next_replay": True, "replay_n": n + 1,
            "flags": [f"replay_too_thin_kb:{usable // 1000}s", f"replay_skipped:{req.source_videos[n].asset_id}"]}


def _passed_over(ctx: RunContext, state: RunState, req, quotes, clauses: Transcript) -> bool:
    """Will _or_next_replay go on to the next replay with this pick (too short)? Then it needs no title: 人间晚秋 paid
    for four titles and their judging, three of them for picks left behind (2026-12-04)."""
    by_i = {c.i: c for c in clauses.lines}
    try:
        total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in quotes.quotes)
    except KeyError:
        return False
    return (total < enough_ms(ctx, req) and not state.get("time_hint") and not state.get("plan")
            and (state.get("replay_n") or 0) + 1 < len(req.source_videos))


PICK_STATE = ("quotes", "quotes_vetted", "proofread", "clauses", "frame_tags", "blocks", "transcript")


def _or_next_replay(ctx: RunContext, state: RunState, req, quotes, by_i: dict, out: dict) -> dict:
    """Too little good speech in this replay for a video: the product's next replay. When none gives enough,
    the one that gave the most."""
    if not ctx.rules.finish:
        return out
    if state.get("shows_product") is False:  # the pictures are another item, and so, mostly, are the words: never
        quotes = quotes.model_copy(update={"polished": False})  # a pick to build on (the quality check refuses it)
        out = {**out, "quotes": ctx.store.put("quotes", quotes)}
    total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in quotes.quotes)
    best = state.get("best_pick")
    mine = {"ms": total, "polished": quotes.polished, "state": {k: out[k] if k in out else state.get(k) for k in PICK_STATE}}
    best = mine if best is None or (quotes.polished, total) > (best.get("polished", False), best["ms"]) else best
    n = state.get("replay_n") or 0
    enough = quotes.polished and total >= enough_ms(ctx, req)
    if enough or state.get("time_hint"):
        return out
    if n + 1 < len(req.source_videos) and not state.get("plan"):
        if not req.options.different:  # thin only for want of unused lines says nothing about the replay
            ctx.store.put_cached(thin_key(req.product.name, quotes.quotes[0].asset_id), {"at": time.time(), "ms": total})
        return {**out, "quotes": None, "next_replay": True, "replay_n": n + 1, "best_pick": best,
                "flags": out["flags"] + [f"replay_too_thin:{total // 1000}s"]}
    return {**out, **best["state"], "best_pick": best}


PICK_AGAIN = {
    "weak_hook": "开头太弱（{}）：换一句更抓人的做开头，其余好的段保留",
    "polish_short": "去掉闲聊、尺码、重复之后只剩 {} 秒，不够长：换成别的、讲商品本身好在哪的完整句子，其余好的段保留",
    "polish_not_applied": "选的段里大部分是闲聊或半句话：重新选，只要讲商品本身好在哪的完整句子",
}
CAPTION_SPLIT_CHARS = 90
TITLE_SEQ = 900  # the opening titles' numbers in the compliance question
TITLES_KEY = "recent-titles"


def _again(call, waits=(3, 10)):
    """`call()`, tried again after short waits: the relay drops a request now and then."""
    from ..agents import AgentFailed

    for wait in (*waits, None):
        try:
            return call()
        except AgentFailed:
            raise
        except Exception:  # noqa: BLE001
            if wait is None:
                raise
            time.sleep(wait)


def _recent_titles(ctx: RunContext) -> list[dict]:
    return (ctx.store.get_cached(TITLES_KEY) or {}).get("titles", [])


def _polish(ctx: RunContext, req, clauses: Transcript, quotes, risky: dict | None = None, clean=None) -> tuple:
    """(quotes, opening titles, trace entries, flags): 旁白打磨 over the pick. A failure leaves the pick as it is."""
    r = ctx.rules
    lines = clauses.lines
    at = {c.i: n for n, c in enumerate(lines)}
    context = []
    for q in quotes.quotes:
        a, b = at[q.line_ids[0]], at[q.line_ids[-1]]
        near = range(max(0, a - AROUND), min(len(lines), b + AROUND + 1))
        # only lines said on from the quote: not across another stretch of the replay
        near = [n for n in near if a <= n <= b or (n < a and lines[a].start_ms - lines[n].end_ms < 15_000)
                or (n > b and lines[n].start_ms - lines[b].end_ms < 15_000)]
        context.append(QuoteContext(seq=q.seq, role=q.role, point=q.point, lines=[
            Context(i=lines[n].i, text=lines[n].text, picked=a <= n <= b, can_start=clean is None or lines[n].i in clean[0],
                    can_end=clean is None or lines[n].i in clean[1], ms=lines[n].end_ms - lines[n].start_ms,
                    pause_after_ms=min(2000, max(0, lines[n + 1].start_ms - lines[n].end_ms)) if n + 1 < len(lines) else 2000)
            for n in near]))
    inp = PolishInput(product=req.product, quotes=context, target_ms=req.options.target_ms,
                      claim_terms=r.claim_terms, banned_words=r.banned_words,
                      banned_word_exceptions=r.banned_word_exceptions, order_talk=r.order_talk,
                      chat_phrases=r.chat_phrases, risky=risky or {},
                      forbidden=[*r.hesitations, *r.undercuts,
                                 *(t for t in r.claim_terms if t not in req.product.verified_claims)], max_quote_ms=r.max_quote_ms, opening_connectives=r.opening_connectives)
    try:
        result = _again(lambda: PolishAgent().run_cached(inp, ctx.models, ctx.store))
    except Exception as e:  # noqa: BLE001  the quality check then refuses the video (plan.polished is False)
        return quotes, [], [], [f"polish_failed:{type(e).__name__}"]
    made = polished(inp, result.output, quotes, {c.i: c for c in lines})
    notes = [] if made else ["polish_not_applied:too_little_left"]
    if made:
        by_i = {c.i: c for c in lines}
        total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in made.quotes)
        if total < enough_ms(ctx, req):
            notes.append(f"polish_short:{total // 1000}")
    if result.output.hook_score <= WEAK_HOOK:
        notes.append(f"weak_hook:{result.output.hook_score}分，{result.output.hook_problem or '泛泛介绍'}")
    return made or quotes, None, [trace("select_quotes", result)], notes


def _proofread(ctx: RunContext, req, quotes, by_i: dict | None = None) -> tuple:
    """(Proofread or None, trace entries). A failure leaves the captions as transcribed."""
    lines = [CaptionLine(seq=q.seq, text=q.text) for q in quotes]
    # in two halves at once (the lines don't depend on each other): the wait is for the longer half only
    total, half, seen = sum(len(x.text) for x in lines), [], 0
    for x in lines:
        if seen and seen * 2 >= total:
            break
        half.append(x)
        seen += len(x.text)
    groups = [g for g in (half, lines[len(half):]) if g] if total > CAPTION_SPLIT_CHARS else [lines]
    inputs = [CaptionInput(product=req.product, lines=g, known_fixes=ctx.rules.caption_fixes,
                           max_chars=ctx.rules.caption_cue_chars) for g in groups]

    def ask(inp):
        return _again(lambda: CaptionAgent().run_cached(inp, ctx.models, ctx.store))

    try:
        with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
            results = list(pool.map(ask, inputs))
    except Exception:  # noqa: BLE001
        return None, []
    done = [proofread(i, r.output) for i, r in zip(inputs, results, strict=True)]
    fixed = Proofread(captions={k: v for p in done for k, v in p.captions.items()},
                      cues={k: v for p in done for k, v in p.cues.items()})
    entries = [trace("select_quotes", r) for r in results]
    if by_i is None or not ctx.rules.finish:
        return fixed, entries
    # a second reader: are the lines whole, and the captions broken where one breathes? (断句审核)
    ask_about = BreaksInput(max_chars=ctx.rules.caption_cue_chars, lines=[
        BreakLine(seq=q.seq, text=fixed.captions.get(q.text, q.text), cues=fixed.cues.get(fixed.captions.get(q.text, q.text), []),
                  before=by_i[q.line_ids[0] - 1].text[-12:] if q.line_ids[0] - 1 in by_i else "",
                  after=by_i[q.line_ids[-1] + 1].text[:12] if q.line_ids[-1] + 1 in by_i else "") for q in quotes])
    try:
        judged = _again(lambda: BreaksAgent().run_cached(ask_about, ctx.models, ctx.store))
    except Exception:  # noqa: BLE001  the code rules still hold (words.py), and the quality check
        return fixed, entries
    by_seq = {q.seq: q.text for q in quotes}
    cues, halves = dict(fixed.cues), {}
    for x in judged.output.lines:
        text = by_seq[x.seq]
        if len(x.cues) > 1:
            cues[fixed.captions.get(text, text)] = x.cues
        if not (x.start_ok and x.end_ok):
            halves[text] = ("开头" if not x.start_ok else "结尾") + f"断在半句话里「{x.problem}」"
    return fixed.model_copy(update={"cues": cues, "halves": halves}), [*entries, trace("select_quotes", judged)]


SHORTLIST_LINES = 56


def _shortlist(inp: SelectInput, rows: list[dict]) -> list[Line]:
    """Use assessed product sentences to give the picker a smaller, varied transcript."""
    r = inp.rules
    if (len(inp.clauses) <= SHORTLIST_LINES or inp.rework_notes or r.focus or r.must_mention
            or r.hook_keywords or r.hook_style != "any"):
        return []
    topics: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("complete") and row.get("usage") in ("as_is", "voice_only"):
            topics.setdefault(row["topic"], []).append(row)
    if len(topics) < 3:
        return []

    def priority(row):
        return (row.get("voice") == "good", row.get("usage") == "as_is", row.get("picture") == "good")

    # Take the best from each topic before another from the largest topic. Keep original clause IDs
    # and whole sentence groups, so an omitted sentence cannot bridge two nonconsecutive ranges.
    ranked = []
    for topic in topics.values():
        ranked.extend(enumerate(sorted(topic, key=priority, reverse=True)))
    ranked.sort(key=lambda item: (-item[0], *priority(item[1])), reverse=True)
    selected = set()
    for _, row in ranked:
        ids = {c.i for c in inp.clauses if c.end_ms > row["start_ms"] and c.start_ms < row["end_ms"]}
        if ids and not ids.intersection(inp.risky) and len(selected | ids) <= SHORTLIST_LINES:
            selected.update(ids)
    lines = [c for c in inp.clauses if c.i in selected]
    return lines if sum(c.end_ms - c.start_ms for c in lines) >= r.target_ms[0] * 2 else []


def _pick(ctx, inp, rows, agent, one_attempt, *, use_shortlist):
    """(the pick, a second one or None as a future, trace entries, flags). Two are asked for at once: from the
    shortlist and from the whole transcript (2026-12-01: up to four picks one after another, 20-40 s each). The
    first good one is used, the other stays in hand for when the polish finds its opening weak."""
    lines = _shortlist(inp, rows) if use_shortlist else []
    entries, flags = [], []
    if ctx.limits.two_picks and not inp.rework_notes:
        return _two_picks(ctx, inp, lines, agent, one_attempt, rows)
    if inp.rework_notes and ctx.rules.finish and (near := sessions(inp, rows, 1)):
        inp = _only(inp, near[0])
    if lines:
        ids = {c.i for c in lines}
        compact = inp.model_copy(update={"clauses": lines, "risky": {i: v for i, v in inp.risky.items() if i in ids},
                                         "pause_after": [i for i in inp.pause_after if i in ids],
                                         "pause_before": [i for i in inp.pause_before if i in ids]})
        try:
            picked = one_attempt.run_cached(compact, ctx.models, ctx.store)
            entries.append(trace("select_quotes", picked))
            if not agent.worth_a_retry(picked.warnings):
                return picked, None, entries, [f"quote_shortlist:{len(lines)}/{len(inp.clauses)}"]
        except AgentFailed:
            pass  # The existing full-transcript picker can still recover an unusable model answer.
        flags.append("quote_shortlist_fallback")
    result = agent.run_cached(inp, ctx.models, ctx.store)
    return result, None, [*entries, trace("select_quotes", result)], flags


# What the polish mends in the pick anyway (it checks the same rules on every quote it keeps): asking for another
# pick first cost 15-25 s in half the runs (2026-12-01).
POLISH_MENDS = ("口头禅", "未核实的材质", "是在说商品的缺点", "剪出来像从半句开始", "尺码/下单话术", "审核会打回", "太碎", "秒，最多", "说了两遍",
                "段，最多", "第一句以连接词开头", "结尾只有")


def _left_after_polish(ctx: RunContext, agent, inp, picked) -> list[str]:
    """The pick's problems worth another pick."""
    left = agent.worth_a_retry(picked.warnings)
    if not ctx.rules.finish:
        return left
    total = sum(quote_ms(inp, q) for q in picked.output.quotes)
    enough = total >= inp.rules.target_ms[0] * ctx.rules.bar.min_length_share * 1.25
    return [w for w in left if not any(m in w for m in POLISH_MENDS) and not (w.startswith("总时长") and enough)]


SESSION_MS = (60_000, 90_000, 150_000, 300_000)  # tried in turn; one sitting: the same outfit, light, room sound and train of thought
BUSY = "裤|裙|包|鞋|靴|衣架|手机|吃|喝|弯腰|俯身|低头|背对|转身离"  # what the frame tags say she is doing with something else
SESSION_ROOM = 1.4  # usable speech a sitting needs, in shortest video lengths


def sessions(inp: SelectInput, rows: list[dict], most: int = 2) -> list[list[Line]]:
    """The stretches of the replay a whole video can come from, best first, apart from one another. An editor cuts one
    sitting tighter; lines from minutes 102, 316 and 99 of a replay sound and look like clips stuck together
    (2026-12-01 review; the published videos and the approved edit stay within a few minutes)."""
    lines = inp.clauses
    good = [(r["start_ms"], r["end_ms"], r.get("topic"), r.get("picture") == "good") for r in rows
            if r.get("usage") in ("as_is", "voice_only") and r.get("complete")]
    worth = {}
    for c in lines:
        hit = next((g for g in good if g[0] < c.end_ms and c.start_ms < g[1]), None)
        ms = c.end_ms - c.start_ms
        worth[c.i] = (ms * (1.0 if hit and hit[3] else 0.7 if hit else 0.0 if good else 0.6), hit[2] if hit else None)
        if c.i in inp.risky:
            worth[c.i] = (0.0, None)
    for span in SESSION_MS:
        if got := _sittings(inp, lines, worth, span, most):
            return got
    return []


def _sittings(inp: SelectInput, lines: list[Line], worth: dict, span: int, most: int) -> list[list[Line]]:
    found = []
    tags = sorted(inp.tags, key=lambda t: t.at_ms) if getattr(inp, "tags", None) else []
    for n, first in enumerate(lines):
        part = []
        for c in lines[n:]:
            if c.end_ms - first.start_ms > span or (part and c.start_ms - part[-1].end_ms > 45_000):
                break
            part.append(c)
        usable = sum(worth[c.i][0] for c in part)
        topics = {worth[c.i][1] for c in part if worth[c.i][1]}
        shown = [t for t in tags if part and part[0].start_ms <= t.at_ms <= part[-1].end_ms] if tags else []
        looks = sum(t.product_visible == "clear" and t.same_item == "yes" and t.shot_type in ("look_full", "look_half")
                    and not re.search(BUSY, t.action or "") for t in shown) / len(shown) if shown else 0.5
        # half by what is said, half by what is seen: her in it, not handling something else
        found.append((usable * (1 + 0.08 * min(5, len(topics))) * (0.4 + 0.6 * looks), usable, part))
    out: list = []
    for _, usable, part in sorted(found, key=lambda f: -f[0]):
        if usable < inp.rules.target_ms[0] * SESSION_ROOM * (0.7 if out else 1.0):
            continue
        if all(part[0].start_ms > o[-1].end_ms or part[-1].end_ms < o[0].start_ms for o in out):
            out.append(part)
        if len(out) == most:
            break
    return out


def _only(inp: SelectInput, lines: list[Line]) -> SelectInput:
    ids = {c.i for c in lines}
    return inp.model_copy(update={"clauses": lines, "risky": {i: v for i, v in inp.risky.items() if i in ids},
                                  "pause_after": [i for i in inp.pause_after if i in ids],
                                  "pause_before": [i for i in inp.pause_before if i in ids]})


def _two_picks(ctx, inp, lines, agent, one_attempt, rows=()):
    from concurrent.futures import FIRST_COMPLETED, wait

    sat = sessions(inp, list(rows)) if ctx.rules.finish else []
    if lines:
        ids = {c.i for c in lines}
        first = inp.model_copy(update={"clauses": lines, "risky": {i: v for i, v in inp.risky.items() if i in ids},
                                       "pause_after": [i for i in inp.pause_after if i in ids],
                                       "pause_before": [i for i in inp.pause_before if i in ids]})
    else:
        first = inp
    second = inp.model_copy(update={"take": inp.take + 1}) if not lines else inp
    if sat:  # one sitting each: two of them, or the best one twice
        first = _only(inp, sat[0])
        second = _only(inp, sat[1]) if len(sat) > 1 else first.model_copy(update={"take": inp.take + 1})
        lines = sat[0]
    pool = ThreadPoolExecutor(max_workers=2)
    short = pool.submit(one_attempt.run_cached, first, ctx.models, ctx.store)
    whole = pool.submit(one_attempt.run_cached, second, ctx.models, ctx.store)
    pool.shutdown(wait=False)
    flags, left, got, failed = [], {short, whole}, {}, []
    while left:
        done, left = wait(left, return_when=FIRST_COMPLETED)
        for fut in sorted(done, key=lambda f: f is not short):
            try:
                got[fut] = fut.result()
            except Exception as e:  # noqa: BLE001  the other one may do
                failed.append(e)
                continue
            if not _left_after_polish(ctx, agent, inp, got[fut]):
                other = whole if fut is short else short
                note = [f"quote_shortlist:{len(lines)}/{len(inp.clauses)}"] if lines and fut is short else []
                return got[fut], (None if other in got else other), [trace("select_quotes", got[fut])], note
    entries = [trace("select_quotes", r) for r in got.values()]
    if dropped := next((e for e in failed if not isinstance(e, AgentFailed)), None):
        if not got:  # a lost connection, not a bad answer: the whole step is tried again
            raise dropped
    if not got:  # neither could be used: as before, with retries
        result = agent.run_cached(inp.model_copy(update={"take": inp.take + 2}), ctx.models, ctx.store)
        return result, None, [trace("select_quotes", result)], ["quote_picks_failed"]
    # neither is good: the better one, corrected once

    def score(r):
        return agent.score(inp, r.output, r.warnings)

    best = min(got.values(), key=score)
    flags.append("quote_picks_retried")
    base = (first if best is got.get(short) else second) if sat else inp
    redo = base.model_copy(update={"rework_notes": best.warnings})
    try:
        again = one_attempt.run_cached(redo, ctx.models, ctx.store)
        entries.append(trace("select_quotes", again))
        if score(again) <= score(best):
            best = again
    except AgentFailed:
        pass  # the better one stands
    return best, None, entries, flags


def _filed_sentences(ctx: RunContext, product: str, asset_id: str) -> list[dict]:
    lookup = getattr(ctx.library, "sentences", None)
    if lookup is None:
        return []
    try:
        rows = lookup(product, asset_id)
    except Exception:  # noqa: BLE001  no knowledge base: pick as before
        return []
    filed_at = getattr(getattr(ctx.library, "store", None), "filed_at", None)
    if not filed_at:
        return rows
    try:  # a stretch filed under look-alikes too: only the product seen there keeps it (clipflow/library/owner.py)
        return own_rows(product, rows, filed_at(asset_id))
    except Exception:  # noqa: BLE001
        return rows


def _from_library(ctx: RunContext, product, clauses: Transcript, rows: list[dict]) -> dict:
    """What the knowledge base knows about these clauses: `risky` (screened ahead of time,
    clipflow/screening.py) and `pause_after` / `pause_before` (where the anchor pauses, so a quote cut
    there sounds clean). Nothing is measured here: the run doesn't wait for it."""
    from ..library.assess import PAUSE_MS

    after, before = set(), set()
    for r in rows:
        if r.get("pause_after_ms") is not None and r["pause_after_ms"] >= PAUSE_MS:
            near = [c.i for c in clauses.lines if abs(c.end_ms - r["end_ms"]) <= 400]
            after.update(near[-1:])
        if r.get("pause_before_ms") is not None and r["pause_before_ms"] >= PAUSE_MS:
            near = [c.i for c in clauses.lines if abs(c.start_ms - r["start_ms"]) <= 400]
            before.update(near[:1])
    return {"risky": _risky_clauses(ctx, product, clauses, rows), "pause_after": sorted(after),
            "pause_before": sorted(before)}


def _risky_clauses(ctx: RunContext, product, clauses: Transcript, rows: list[dict]) -> dict[int, str]:
    """{clause number: why the review would send it back} from the sentences screened ahead of time
    (clipflow/screening.py). Sentences not screened yet are screened in the background, for the
    next run: this run doesn't wait for them."""
    from ..screening import known, risky, screen

    verdicts = known(ctx.store, product, [r["text"] for r in rows])
    if missing := [r["text"] for r in rows if r["text"] not in verdicts]:
        threading.Thread(target=screen, args=(ctx.models, ctx.store, product, missing), daemon=True).start()
    out = {}
    for r in rows:
        label = risky(verdicts.get(r["text"], []))
        if label:
            for c in clauses.lines:
                if c.start_ms < r["end_ms"] and r["start_ms"] < c.end_ms:
                    out[c.i] = label
    return out


def _without(inp, lines: list[Line], quotes, answer, drop: set[int]):
    """(quotes, answer) without the flagged middle lines, when what is left still reaches the shortest
    allowed length; else None."""
    from ..agents.compliance import ComplianceAnswer

    if not drop or any(q.seq in drop and q.role != "middle" for q in quotes.quotes):
        return None
    kept = [q for q in quotes.quotes if q.seq not in drop]
    by_i = {c.i: c for c in lines}  # all of them: the polish may take in lines the pick wasn't offered
    total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in kept)
    if total < inp.rules.target_ms[0]:
        return None
    return (quotes.model_copy(update={"quotes": kept}),
            ComplianceAnswer(findings=[f for f in answer.findings if f.seq not in drop]))
