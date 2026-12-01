"""Nodes 3–7: the slice-mode front (replay → the anchor's best lines). Run as the `slice_front` subgraph."""
from concurrent.futures import ThreadPoolExecutor

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ..agents import AgentFailed, CaptionAgent, ComplianceAgent, LocateAgent, SelectQuotesAgent, VisionAgent
from ..agents.captions import CaptionInput, CaptionLine, proofread
from ..agents.polish import AROUND, WEAK_HOOK, Context, PolishAgent, PolishInput, QuoteContext, polished, ranked_titles
from ..agents.compliance import ReviewShot, quote_input, vetted
from ..agents.locate import LocateInput, to_blocks
from ..agents.script import QuoteRules, RefHook, SelectInput, to_quotes
from ..agents.vision import VisionInput, to_frame_tags
from ..contracts import Block, FrameTags, Line, ProductBlocks, TimeRange, Transcript
from ..contracts.request import parse_ms
from ..graph.context import RunContext
from ..graph.state import RunState
from ._util import load, request, rework_notes, trace, warning_flags
from .plan import prefetch_plan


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
        return {"clauses": ctx.store.put("clauses", clauses)}
    # Word timestamps came back empty (an ASR hiccup on these ranges): use the line-level transcript
    # inside the blocks. Cuts are less exact, but the run goes on, flagged, instead of feeding the
    # quote agent nothing.
    transcript = load(ctx, state, "transcript", Transcript)
    inside = [ln for ln in transcript.lines if any(r.start_ms <= ln.start_ms < r.end_ms for r in ranges)]
    fallback = Transcript(asset_id=blocks.asset_id, model=f"{transcript.model} (lines, no word timestamps)",
                          lines=inside)
    return {"clauses": ctx.store.put("clauses", fallback), "flags": ["no_word_timestamps:using_line_transcript"]}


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
    # Too little of this replay is the product (often another item filed under its name): the next linked
    # replay, rather than a video that can't reach the bar. Never after a person named the stretch.
    n, short = state.get("replay_n") or 0, sum(b.end_ms - b.start_ms for b in kept) < ctx.limits.min_product_ms
    out["next_replay"] = bool(short and not state.get("time_hint") and n + 1 < len(req.source_videos))
    out["shows_product"] = not short
    if out["next_replay"]:
        out["replay_n"] = n + 1
        out["flags"] = flags + [f"replay_skipped:{blocks.asset_id}"]
    return out


def select_quotes(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """7. 脚本生成 Agent (slice task): pick the anchor's own clauses, checked by code."""
    ctx = runtime.context
    req = request(ctx, state)
    clauses = load(ctx, state, "clauses", Transcript)
    tags = load(ctx, state, "frame_tags", FrameTags).tags if state.get("frame_tags") else []
    r = ctx.rules
    rows = _filed_sentences(ctx, req.product.name, clauses.asset_id)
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
        reference_hooks=[RefHook(**h) for h in ctx.cases.hooks(
            req.product.category, "，".join([req.product.name, *req.options.focus, *req.product.selling_points]),
            req.options.hook_style)],
        rework_notes=rework_notes(ctx, state, "content"),
        **_from_library(ctx, req.product, clauses, rows),
    )
    agent = SelectQuotesAgent()
    rework_agent = SelectQuotesAgent()
    rework_agent.max_attempts = 1  # a re-pick gets one call; the better of the two picks goes on
    result, entries, flags = _pick(ctx, inp, rows, agent, rework_agent, use_shortlist=not state.get("time_hint"))
    quotes = to_quotes(inp, result.output)
    # Check the lines for compliance now, while they are only lines: a content problem found here
    # costs one more pick, not a pick plus a storyboard and a footage match (it used to be found
    # only after both). The selling-point match and the storyboard for the same lines run meanwhile
    # (prefetch_plan), so storyboard finds both cached when the lines pass. A rework that
    # auto_review asked for is checked once.
    rounds = 0 if inp.rework_notes else ctx.limits.review_rounds  # 0: check once (drop lines, no re-pick)
    best = None
    titles: list = []
    if ctx.rules.finish:
        quotes, titles, more, notes = _polish(ctx, req, clauses, quotes, inp.risky)
        entries += more
        flags += notes
        wrong = [n for n in notes if n.startswith(("weak_hook", "polish_short", "polish_not"))]
        if wrong and not inp.rework_notes:  # one better pick
            redo = inp.model_copy(update={"rework_notes": [PICK_AGAIN[n.partition(":")[0]].format(n.partition(":")[2])
                                                           for n in wrong]})
            try:
                again = rework_agent.run_cached(redo, ctx.models, ctx.store)
                q2, t2, more, notes2 = _polish(ctx, req, clauses, to_quotes(redo, again.output), inp.risky)
                entries += [trace("select_quotes", again), *more]
                left = [n for n in notes2 if n.startswith(("weak_hook", "polish_short", "polish_not"))]
                def worth(ns):  # fewer problems, then the stronger opening
                    hook = next((int(n.split(":")[1][0]) for n in ns if n.startswith("weak_hook")), 5)
                    return -len([n for n in ns if not n.startswith("weak_hook")]), hook

                if worth(left) > worth(wrong):
                    quotes, titles, result = q2, t2, again
                    flags = [f for f in flags if f not in wrong] + notes2
            except AgentFailed as e:
                flags.append(f"select_quotes_rework_failed:{e}")
    # Not `with`: leaving it would wait for every prefetch, also those of picks the check rejected
    # (their storyboard took up to a minute and nobody needs it; 2026-11-28 benchmark).
    pool = ThreadPoolExecutor(max_workers=3)
    try:
        for n in range(rounds + 1):
            prefetch = pool.submit(prefetch_plan, ctx, state, req, quotes.quotes)
            captions = pool.submit(_proofread, ctx, req, quotes.quotes)  # 字幕校对, also meanwhile
            answer = None
            try:
                question = quote_input(req.product, quotes.quotes)  # the opening titles are checked with the lines
                question = question.model_copy(update={"shots": question.shots + [
                    ReviewShot(seq=TITLE_SEQ + k, purpose="hook", line=t.text, caption=t.text)
                    for k, t in enumerate(titles)]})
                checked = ComplianceAgent().run_cached(question, ctx.models, ctx.store)
                bad = {f.seq - TITLE_SEQ for f in checked.output.findings if f.seq >= TITLE_SEQ}
                titles = [t for k, t in enumerate(titles) if k not in bad]
                answer = checked.output.model_copy(update={"findings": [f for f in checked.output.findings
                                                                        if f.seq < TITLE_SEQ]})
                entries.append(trace("select_quotes", checked))
            except AgentFailed as e:
                flags.append(f"compliance_model_unavailable:{e}")
            fixed, caption_entry = captions.result()
            entries += [caption_entry] if caption_entry else []
            fixes = [f for f in answer.findings if f.severity == "fix"] if answer else []
            if best is None or len(fixes) < best[0]:
                best = (len(fixes), quotes, answer, result, fixed, prefetch)
            if answer is None or not fixes or n == rounds:
                break
            shorter = _without(inp, quotes, answer, {f.seq for f in fixes})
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
    flags += warning_flags("select_quotes", result)  # of the pick that goes on
    if titles and answer is not None:  # checked: the first one left
        quotes = quotes.model_copy(update={"title": titles[0].text, "title_style": titles[0].style})
        recent = [x for x in _recent_titles(ctx) if x["product"] != req.product.name]
        ctx.store.put_cached(TITLES_KEY, {"titles": [{"product": req.product.name, "style": titles[0].style,
                                                      "text": titles[0].text}, *recent][:12]})
    out = {"quotes": ctx.store.put("quotes", quotes),
            "quotes_vetted": ctx.store.put("vetted", vetted(quotes.quotes, answer)) if answer else None,
            "proofread": ctx.store.put("proofread", fixed) if fixed and (fixed.captions or fixed.cues) else None,
            "trace": entries, "flags": list(dict.fromkeys(flags)), "next_replay": False}
    return _or_next_replay(ctx, state, req, quotes, {c.i: c for c in clauses.lines}, out)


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
    enough = quotes.polished and total >= req.options.target_ms[0] * ctx.rules.bar.min_length_share + 500
    if enough or state.get("time_hint"):
        return out
    if n + 1 < len(req.source_videos) and not state.get("plan"):
        return {**out, "quotes": None, "next_replay": True, "replay_n": n + 1, "best_pick": best,
                "flags": out["flags"] + [f"replay_too_thin:{total // 1000}s"]}
    return {**out, **best["state"], "best_pick": best}


PICK_AGAIN = {
    "weak_hook": "开头太弱（{}）：换一句更抓人的做开头，其余好的段保留",
    "polish_short": "去掉闲聊、尺码、重复之后只剩 {} 秒，不够长：换成别的、讲商品本身好在哪的完整句子，其余好的段保留",
    "polish_not_applied": "选的段里大部分是闲聊或半句话：重新选，只要讲商品本身好在哪的完整句子",
}
TITLE_SEQ = 900  # the opening titles' numbers in the compliance question
TITLES_KEY = "recent-titles"


def _again(call, waits=(3, 10)):
    """`call()`, tried again after short waits: the relay drops a request now and then."""
    import time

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


def _polish(ctx: RunContext, req, clauses: Transcript, quotes, risky: dict | None = None) -> tuple:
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
            Context(i=lines[n].i, text=lines[n].text, picked=a <= n <= b, ms=lines[n].end_ms - lines[n].start_ms,
                    pause_after_ms=min(2000, max(0, lines[n + 1].start_ms - lines[n].end_ms)) if n + 1 < len(lines) else 2000)
            for n in near]))
    inp = PolishInput(product=req.product, quotes=context, target_ms=req.options.target_ms,
                      recent_titles=[f"{x['style']}|{x['text']}" for x in _recent_titles(ctx)
                                     if x["product"] != req.product.name][:8],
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
        if total < req.options.target_ms[0] * r.bar.min_length_share + 500:
            notes.append(f"polish_short:{total // 1000}")
    if result.output.hook_score <= WEAK_HOOK:
        notes.append(f"weak_hook:{result.output.hook_score}分，{result.output.hook_problem or '泛泛介绍'}")
    return made or quotes, ranked_titles(inp, result.output), [trace("select_quotes", result)], notes


def _proofread(ctx: RunContext, req, quotes) -> tuple:
    """(Proofread or None, trace entry or None). A failure leaves the captions as transcribed."""
    inp = CaptionInput(product=req.product, lines=[CaptionLine(seq=q.seq, text=q.text) for q in quotes],
                       known_fixes=ctx.rules.caption_fixes, max_chars=ctx.rules.caption_cue_chars)
    try:
        result = _again(lambda: CaptionAgent().run_cached(inp, ctx.models, ctx.store))
    except Exception:  # noqa: BLE001
        return None, None
    return proofread(inp, result.output), trace("select_quotes", result)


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
    lines = _shortlist(inp, rows) if use_shortlist else []
    entries, flags = [], []
    if lines:
        ids = {c.i for c in lines}
        compact = inp.model_copy(update={"clauses": lines, "risky": {i: v for i, v in inp.risky.items() if i in ids},
                                         "pause_after": [i for i in inp.pause_after if i in ids],
                                         "pause_before": [i for i in inp.pause_before if i in ids]})
        try:
            picked = one_attempt.run_cached(compact, ctx.models, ctx.store)
            entries.append(trace("select_quotes", picked))
            if not agent.worth_a_retry(picked.warnings):
                return picked, entries, [f"quote_shortlist:{len(lines)}/{len(inp.clauses)}"]
        except AgentFailed:
            pass  # The existing full-transcript picker can still recover an unusable model answer.
        flags.append("quote_shortlist_fallback")
    result = agent.run_cached(inp, ctx.models, ctx.store)
    return result, [*entries, trace("select_quotes", result)], flags


def _filed_sentences(ctx: RunContext, product: str, asset_id: str) -> list[dict]:
    lookup = getattr(ctx.library, "sentences", None)
    if lookup is None:
        return []
    try:
        return lookup(product, asset_id)
    except Exception:  # noqa: BLE001  no knowledge base: pick as before
        return []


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
        import threading

        threading.Thread(target=screen, args=(ctx.models, ctx.store, product, missing), daemon=True).start()
    out = {}
    for r in rows:
        label = risky(verdicts.get(r["text"], []))
        if label:
            for c in clauses.lines:
                if c.start_ms < r["end_ms"] and r["start_ms"] < c.end_ms:
                    out[c.i] = label
    return out


def _without(inp, quotes, answer, drop: set[int]):
    """(quotes, answer) without the flagged middle lines, when what is left still reaches the shortest
    allowed length; else None."""
    from ..agents.compliance import ComplianceAnswer

    if not drop or any(q.seq in drop and q.role != "middle" for q in quotes.quotes):
        return None
    kept = [q for q in quotes.quotes if q.seq not in drop]
    by_i = {c.i: c for c in inp.clauses}
    total = sum(by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms for q in kept)
    if total < inp.rules.target_ms[0]:
        return None
    return (quotes.model_copy(update={"quotes": kept}),
            ComplianceAnswer(findings=[f for f in answer.findings if f.seq not in drop]))
