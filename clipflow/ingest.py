"""Material intake (phase 4): what to file in the library for one media file. Engine code only; the
`ingest` workflow (workflows/ingest.py) runs these steps as a platform task and publishes the result.

- A replay: transcribe it, then ask the 商品定位 Agent, product by product, where it is sold. The same
  agent, chunks and merging as `locate_product` in a clip run, so their answers are shared through
  the cache. Each found stretch becomes a `sell_block` segment with the quotes that identify it.
- Its sentences, once a person confirmed the stretches (`selling_sentences`): the stretches' clauses,
  joined into sentences and labelled by the same agent's second task (逐句筛选); only the sentences
  about this product are kept, each with its topic. That is the knowledge base's sentence library.
- Product footage (one short clip of a known product and colour): sample a frame every 2 s, have the
  画面理解 Agent tag them, and keep each run of frames that clearly show this product as a `shot`
  segment, with its shot type and colour.

Model answers are cached by input (the agents' store), so a retry repeats no model call.
"""
from collections import Counter
from collections.abc import Callable

from .agents import AgentFailed, LocateAgent, SentenceAgent, VisionAgent
from .agents.locate import LocateInput, to_blocks
from .agents.sentences import Clause, SentenceInput
from .agents.vision import VisionInput
from .contracts import Line, Product, TimeRange
from .graph.context import RunContext
from .library.store import Segment
from .nodes.slice import _merge as merge_blocks
from .nodes.slice import chunks

FRAME_EVERY_MS = 2000
FRAMES_PER_CALL = 6
SETTLE_MS = 1000  # the first second of a hand-held clip is the camera settling
MIN_SHOT_MS = 1500
CLAUSES_PER_CALL = 150  # 逐句筛选: clauses per model call (about 4 minutes of speech)
OVERLAP_MS = 300  # clauses overlapping by more than this say the same words twice
EDGE_MS = 500  # a clause this close to a stretch's edge still belongs to it
# Sentences about price, links, stock or "buy now" and nothing about the product itself: not knowledge
# (a sentence that also explains a feature is tagged by that feature, so it stays).
NOT_FEATURES = {"价格优惠", "促单"}


class IngestFailed(RuntimeError):
    pass


def sell_blocks(ctx: RunContext, asset: str, products: list[Product],
                check: Callable[[], None] = lambda: None,
                step: Callable[[str], None] = lambda name: None) -> tuple[list[Segment], list[str]]:
    """(segments, names of products not found in this replay)."""
    step("转写")
    transcript = ctx.asr.transcribe(asset)
    segments, missing = [], []
    said = "".join(ln.text for ln in transcript.lines)
    for product in products:
        check()
        if not mentioned(product, said):  # never says what kind of garment it is: not sold here
            missing.append(product.name)
            continue
        step(f"定位商品：{product.name}")
        inputs = [LocateInput(product=product, asset_id=asset, lines=chunk)
                  for chunk in chunks(transcript.lines, ctx.limits.locate_lines_per_call,
                                      ctx.limits.locate_overlap_lines)]
        found = []
        for inp, result in zip(inputs, LocateAgent().run_many(inputs, ctx.models, ctx.store,
                                                               ctx.limits.model_concurrency), strict=True):
            if isinstance(result, AgentFailed):  # a missed chunk would silently lose a block: fail, retry later
                where = f"{product.name}，第 {inp.lines[0].i}–{inp.lines[-1].i} 行"
                raise IngestFailed(f"商品定位失败（{where}）：{result}")
            found += [b for b in to_blocks(inp, result.output).blocks if b.confidence != "low"]
        blocks = merge_blocks(found)
        if not blocks:
            missing.append(product.name)
        for b in blocks:
            said = "".join(ln.text for ln in transcript.lines if ln.end_ms > b.start_ms and ln.start_ms < b.end_ms)
            segments.append(Segment(product=product.name, kind="sell_block", start_ms=b.start_ms, end_ms=b.end_ms,
                                    confidence=b.confidence, evidence=b.evidence, text=said[:2000]))
    if segments:
        # Word timestamps for the selling stretches now, while nobody waits: a clip run's refine_words
        # step then finds them cached instead of spending minutes on the GPU (the ASR keeps them by window).
        check()
        step("逐字时间戳")
        ctx.asr.clauses(asset, [TimeRange(start_ms=s.start_ms, end_ms=s.end_ms) for s in segments])
    return segments, missing


# The kind of garment a category names, as an anchor would say it. A replay that never says any of a
# product's words doesn't sell it: searching it anyway cost ~4 model calls per product per replay, for
# every product in the catalog (2026-11-28 review). Generous on purpose: one mention is enough.
GARMENT_WORDS = ("羽绒服", "大衣", "外套", "夹克", "西装", "风衣", "卫衣", "毛衣", "针织", "开衫", "衬衫", "打底",
                 "马甲", "背心", "T恤", "t恤", "连衣裙", "半身裙", "裙", "裤", "衫", "衣", "靴", "鞋", "包")


def mentioned(product: Product, said: str) -> bool:
    """Does the transcript say the product's name or the kind of garment it is? True when unsure."""
    if product.name and product.name in said:
        return True
    category = product.category or ""
    words = [w for w in GARMENT_WORDS if w in category]
    if not words:  # a category this list doesn't know: search it
        return True
    return any(w in said for w in words)


def stretch_clauses(clauses: list[Line], lines: list[Line], start_ms: int, end_ms: int) -> list[Line]:
    """The clauses inside one stretch, cleaned: in time order, a clause that repeats an overlapping one
    dropped (word windows transcribed twice), and any stretch of speech the word-timed pass missed
    filled with the line-level transcript (Whisper sometimes returns almost nothing for a window)."""
    def inside(c):
        return c.start_ms >= start_ms - EDGE_MS and c.end_ms <= end_ms + EDGE_MS

    kept: list[Line] = []
    for c in sorted(filter(inside, clauses), key=lambda c: c.start_ms):
        if kept and c.start_ms < kept[-1].end_ms - OVERLAP_MS:
            continue
        kept.append(c)
    for ln in filter(inside, lines):  # holes: lines no word-timed clause overlaps
        if not any(c.end_ms > ln.start_ms + OVERLAP_MS and c.start_ms < ln.end_ms - OVERLAP_MS for c in kept):
            kept.append(ln.model_copy(update={"words": None}))
    return [c.model_copy(update={"i": n}) for n, c in enumerate(sorted(kept, key=lambda c: c.start_ms))]


def _batches(clauses: list[Clause]) -> list[list[Clause]]:
    """At most CLAUSES_PER_CALL per call, each batch ending at the longest pause near its end, so a
    sentence is rarely cut in two."""
    out, rest = [], clauses
    while len(rest) > CLAUSES_PER_CALL:
        tail = range(CLAUSES_PER_CALL - 20, CLAUSES_PER_CALL)
        cut = max(tail, key=lambda k: rest[k].start_ms - rest[k - 1].end_ms)
        out.append(rest[:cut])
        rest = rest[cut:]
    return out + [rest] if rest else out


def selling_sentences(ctx: RunContext, asset: str, segments: list[dict],
                      check: Callable[[], None] = lambda: None,
                      step: Callable[[str], None] = lambda name: None) -> list[dict]:
    """For each confirmed `sell_block` (dicts as in an ingest proposal), its sentences about the product.
    Returns the segments with `sentences` (kept: start_ms, end_ms, text, topic, complete, words) and
    `skipped` (how many sentences were about something else). Shots pass through unchanged."""
    blocks = [s for s in segments if s["kind"] == "sell_block"]
    if not blocks:
        return segments
    step("逐句切分")
    lines = ctx.asr.transcribe(asset).lines
    clauses = ctx.asr.clauses(asset, [TimeRange(start_ms=s["start_ms"], end_ms=s["end_ms"]) for s in blocks]).lines
    out = []
    for seg in segments:
        if seg["kind"] != "sell_block":
            out.append(seg)
            continue
        check()
        product = ctx.catalog.get(seg["product"])
        found = stretch_clauses(clauses, lines, seg["start_ms"], seg["end_ms"])
        if not found:
            out.append({**seg, "sentences": [], "skipped": 0})
            continue
        step(f"逐句筛选：{product.name} {_clock(seg['start_ms'])}")
        listed = [Clause(i=c.i, start_ms=c.start_ms, end_ms=c.end_ms, text=c.text) for c in found]
        inputs = [SentenceInput(product=product, clauses=b) for b in _batches(listed)]
        kept, skipped = [], 0
        for result in SentenceAgent().run_many(inputs, ctx.models, ctx.store, ctx.limits.model_concurrency):
            if isinstance(result, AgentFailed):  # a lost batch would silently lose sentences: fail, retry later
                raise IngestFailed(f"逐句筛选失败（{product.name}）：{result}")
            for x in result.output.sentences:
                if x.about != "product" or x.topic in NOT_FEATURES:
                    skipped += 1
                    continue
                part = found[x.first:x.last + 1]
                words = [w.model_dump() for c in part for w in (c.words or [])]
                kept.append({"start_ms": part[0].start_ms, "end_ms": part[-1].end_ms,
                             "text": "".join(c.text for c in part).strip().rstrip(",，"), "topic": x.topic,
                             "complete": x.complete, "words": words if all(c.words for c in part) else None})
        check()
        step(f"逐句看画面：{product.name} {_clock(seg['start_ms'])}")
        judged = judge_pictures(ctx, asset, product, seg, kept)  # also stores the frame tags on `seg`
        out.append({**seg, "sentences": judged, "skipped": skipped})
    return out


def judge_pictures(ctx: RunContext, asset: str, product: Product, seg: dict, sentences: list[dict]) -> list[dict]:
    """What the viewer sees while each sentence is said, from the frames the 画面理解 Agent tags on the
    stretch's 2 s grid (the same frames a clip run's `look` step uses, so its answers are cached).
    Every sentence is kept: a bad picture makes it voice only, it doesn't drop it. If the vision model
    fails, the sentences are filed with `unknown`, not lost."""
    if not sentences:
        return sentences
    frames = ctx.frames.sample(asset, [TimeRange(start_ms=seg["start_ms"], end_ms=seg["end_ms"])],
                               ctx.limits.frame_every_ms)
    tags = {}
    if frames:
        refs = ctx.library.reference_images(product.name)
        step = ctx.limits.frames_per_call
        inputs = [VisionInput(product=product.name, category=product.category, colors=product.colors,
                              frames=frames[i:i + step], reference_paths=refs) for i in range(0, len(frames), step)]
        for inp, result in zip(inputs, VisionAgent().run_many(inputs, ctx.models, ctx.store,
                                                              ctx.limits.model_concurrency), strict=True):
            if isinstance(result, AgentFailed):
                continue  # those frames stay untagged → the sentences there are `unknown`
            by_index = {f.index: f for f in inp.frames}
            tags |= {t.index: (by_index[t.index], t) for t in result.output.tags if t.index in by_index}
    tagged = sorted(tags.values(), key=lambda ft: ft[0].at_ms)
    seg["frames"] = [{"at_ms": f.at_ms, "path": f.path, **t.model_dump(include={
        "shot_type", "product_visible", "same_item", "color", "action", "note"})} for f, t in tagged]
    out = []
    for x in sentences:
        inside = [ft for ft in tagged if x["start_ms"] <= ft[0].at_ms <= x["end_ms"]]
        if not inside and tagged:  # a sentence shorter than the grid: the nearest frame
            mid = (x["start_ms"] + x["end_ms"]) // 2
            near = min(tagged, key=lambda ft: abs(ft[0].at_ms - mid))
            inside = [near] if abs(near[0].at_ms - mid) <= ctx.limits.frame_every_ms else []
        out.append({**x, **picture_of(inside, ctx.rules.picture_distractions)})
    return assess_sentences(ctx, asset, out)


def assess_sentences(ctx: RunContext, asset: str, sentences: list[dict]) -> list[dict]:
    """The anchor's words and the picture judged separately, then what generation may do with each
    sentence (library/assess.py). Local: the editing rules, the audio level, OpenCV for the picture."""
    from concurrent.futures import ThreadPoolExecutor

    from .library.assess import ASSESSED, picture_issues, speech_rate, usage_of, voice_issues, voice_of

    level = getattr(ctx.asr, "loudness", None)
    pausing = getattr(ctx.asr, "pauses", None)
    absent = getattr(ctx.frames, "absent", None)

    def one(x):
        loud = _safe(level, asset, x["start_ms"], x["end_ms"])
        pauses = _safe(pausing, asset, x["start_ms"], x["end_ms"])
        away = _safe(absent, asset, x["start_ms"], x["end_ms"]) or []
        v = voice_issues(x["text"], x["start_ms"], x["end_ms"], x["complete"], x.get("words"), ctx.rules, loud,
                         pauses)
        p = picture_issues(x.get("picture", "unknown"), x.get("picture_note", ""), away,
                           ctx.rules.picture_distractions)
        if x.get("picture_reason") and not any(i["code"] in ("distraction", "other_item") for i in p):
            p = [i for i in p if i["code"] != "not_visible"] + [{"code": x["picture_reason"], "detail": ""}]
        voice = voice_of(v)
        return {**{k: val for k, val in x.items() if k != "picture_reason"}, "voice": voice, "voice_issues": v,
                "picture_issues": p, "usage": usage_of(voice, x.get("picture", "unknown"), p),
                "speech_rate": speech_rate(x["text"], x.get("words"), x["start_ms"], x["end_ms"]),
                "loudness_db": loud, "away_ms": sum(b - a for a, b in away), "assessed": ASSESSED,
                "pause_before_ms": pauses[0] if pauses else None, "pause_after_ms": pauses[1] if pauses else None}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, sentences))


def _safe(fn, *args):
    try:
        return fn(*args) if fn else None
    except Exception:  # noqa: BLE001  not measured: the rules that need it are skipped
        return None


def picture_of(frames: list, distractions: list[str] = ()) -> dict:
    """good: the product clearly in view at least half the time; ok: in view (partly) at least half the
    time; bad: mostly not in view, another item, or any frame showing a distraction (eating …);
    unknown: no tagged frame."""
    if not frames:
        return {"picture": "unknown", "picture_note": "", "picture_frame": None}
    seen = [t for _, t in frames if t.product_visible != "none" and t.same_item != "no"]
    clear = [t for t in seen if t.product_visible == "clear"]
    best = max(frames, key=lambda ft: (ft[1].product_visible == "clear", ft[1].product_visible == "partial"))
    distracted = [t.action for _, t in frames if t.action and any(d in t.action for d in distractions)]
    if distracted:
        return {"picture": "bad", "picture_note": "画面里：" + "；".join(dict.fromkeys(distracted))[:110],
                "picture_frame": best[0].path, "picture_reason": "distraction"}
    if len(clear) * 2 >= len(frames):
        verdict = "good"
    elif len(seen) * 2 >= len(frames):
        verdict = "ok"
    else:
        verdict = "bad"
    other = sum(t.same_item == "no" for _, t in frames) * 2 > len(frames)
    notes = [t.action or t.note for _, t in frames if (t.action or t.note)]
    return {"picture": verdict, "picture_note": "；".join(dict.fromkeys(notes))[:120], "picture_frame": best[0].path,
            "picture_reason": ("other_item" if other else "not_visible") if verdict == "bad" else ""}


def _clock(ms: int) -> str:
    s = ms // 1000
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def footage_shots(ctx: RunContext, asset: str, product: Product, color: str | None, duration_ms: int,
                  references: list[str] = (), check: Callable[[], None] = lambda: None,
                  step: Callable[[str], None] = lambda name: None) -> list[Segment]:
    """The stretches of one clip that clearly show this product."""
    if duration_ms <= SETTLE_MS + MIN_SHOT_MS:
        return []
    step("抽帧")
    # end a little before the last frame: a grid time exactly at the end of the file has no picture
    frames = ctx.frames.sample(asset, [TimeRange(start_ms=SETTLE_MS, end_ms=duration_ms - 300)], FRAME_EVERY_MS)
    check()
    step("画面理解")
    batches = [frames[i:i + FRAMES_PER_CALL] for i in range(0, len(frames), FRAMES_PER_CALL)]
    inputs = [VisionInput(product=product.name, category=product.category, colors=product.colors, frames=b,
                          reference_paths=list(references)) for b in batches]
    tags = {}
    for result in VisionAgent().run_many(inputs, ctx.models, ctx.store, ctx.limits.model_concurrency):
        if isinstance(result, AgentFailed):
            raise IngestFailed(f"画面理解失败：{result}")
        tags |= {t.index: t for t in result.output.tags}

    runs, current = [], []
    for f in frames:  # consecutive frames that show this product make one shot
        t = tags.get(f.index)
        if t and t.product_visible != "none" and t.same_item != "no":
            current.append((f, t))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)

    half = FRAME_EVERY_MS // 2
    out = []
    for run in runs:
        start = max(SETTLE_MS, run[0][0].at_ms - half)
        end = min(duration_ms, run[-1][0].at_ms + half)
        if end - start < MIN_SHOT_MS:
            continue
        kinds = Counter(t.shot_type for _, t in run)
        seen_colors = Counter(t.color for _, t in run if t.color)
        clear = sum(t.product_visible == "clear" for _, t in run)
        out.append(Segment(
            product=product.name, kind="shot", start_ms=start, end_ms=end, shot_type=kinds.most_common(1)[0][0],
            color=color or (seen_colors.most_common(1)[0][0] if seen_colors else None),
            quality="good" if clear * 2 >= len(run) else "ok",
            frames=[{"at_ms": f.at_ms, "path": f.path, "shot_type": t.shot_type, "product_visible": t.product_visible,
                     "same_item": t.same_item, "color": t.color} for f, t in run]))
    return out


def probe_ms(path: str) -> int:
    """The file's duration (ffprobe)."""
    from .workers.pilot import common, path_of

    return int(round(float(common.probe(path_of(path))["format"]["duration"]) * 1000))
