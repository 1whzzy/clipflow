"""Nodes 14–18: the shared video stage (Plan → Timeline → MP4 → checks → human review → delivery)."""
import re
from pathlib import PurePosixPath

from langgraph.runtime import Runtime

from ..agents.captions import fits
from ..contracts import (
    AudioItem, Caption, Decision, Delivery, EndCard, FrameTags, Plan, Product, QCCheck, QCReport, RenderResult, RunRequest,
    Timeline, Transcript, VideoItem,
)
from ..contracts.timeline import Overlay
from ..finish import (
    _held, bar_problems, breathe_voice, cue_times, cues_from_words, editorial_focus, faster, finish, retail_graphics,
    said, showcase_packaging,
)
from ..graph.context import RunContext
from ..graph.state import RunState
from ._human import ask, blocking_issues, waivable_findings
from ._util import load, request
from .plan import _presenter_opening, apply_edits, named_color, wanted_parts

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
    clips = [c for c in (shot.clip, *shot.cutaways) if c is not None]  # a shot may have no clip of its own (F-04)
    out, off = [], 0
    for n, clip in enumerate(clips):
        left = shot.duration_ms - off
        length = left if n == len(clips) - 1 else min(left, clip.out_ms - clip.in_ms)
        if length <= 0:  # a picture that lasts no time: skipped, the next one shows instead
            continue
        out.append((clip, off, length))
        off += length
    if off < shot.duration_ms:  # the cutaways ran short: the last picture holds to the end
        if out:
            clip, start, _ = out[-1]
            out[-1] = (clip, start, shot.duration_ms - start)
        else:  # nothing to show: the shot keeps its time as a hole, as before
            out.append((None, 0, shot.duration_ms))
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
        product = on_screen_host(ctx, req.product, plan)
        find_details = _detail_finder(ctx, req.product)
        tags = load(ctx, state, "frame_tags", FrameTags).tags if state.get("frame_tags") else []
        tl = finish(tl, product, _pauses(ctx), getattr(ctx.frames, "face", None),
                    title=plan.title, accent=plan.title_accent, look=plan.title_look,
                    chars=_characters(plan), details=None if ctx.rules.showcase_packaging else find_details,
                    hosts=ctx.rules.hosts, mascot=ctx.rules.progress_mascot)
        if plan.mode == "slice":
            tl = faster(tl, fitted_tempo(ctx, req, tl))
            if ctx.limits.sticker:
                tl = with_sticker(ctx, tl)
            if tags:
                tl = opening_shows_it(tl, tags, _sharp(ctx))
        if ctx.rules.showcase_packaging:
            footage = ctx.library.find(product.name, product.colors, None, 0)
            presenter_assets = set(getattr(ctx.catalog, "presenter_footage", lambda _: [])(product.name))
            if plan.mode == "slice":
                tl = _align_cutaways(tl, footage, find_details)
                if find_details:
                    tl = _add_hardware_insert(tl, footage, find_details)
                tl = _presenter_ending(ctx, tl, product)
                tl = _break_long_live(ctx, tl, product, footage, find_details)
            elif plan.mode == "material":
                tl = breathe_voice(tl)
            if find_details:
                tl = editorial_focus(tl, find_details)
            tl = showcase_packaging(tl, product, ctx.rules.hosts, title=plan.title if ctx.limits.hook_title else "",
                                    footage=footage, presenter_assets=presenter_assets)
            if find_details:
                swatches = _verified_swatches(ctx, tl, product, tags, footage, find_details,
                                              allow_mid=(plan.mode == "material"))
                if swatches:
                    tl = tl.model_copy(update={"overlays": [*tl.overlays, *swatches]})
        if ctx.rules.retail_graphics:
            tl = retail_graphics(tl, product.name)
        if ctx.rules.lift_product_footage:
            live_assets = {item.asset_id for item in tl.audio if item.kind == "live"}
            tl = tl.model_copy(update={"video": [
                item.model_copy(update={"lift_shadows": True})
                if not item.live and item.asset_id not in live_assets else item for item in tl.video
            ]})
    if ctx.rules.hide_product_specs:
        tl = tl.model_copy(update={"hide_product_specs": True})
    return {"timeline": ctx.store.put("timeline", tl)}


def _align_cutaways(tl: Timeline, footage, find) -> Timeline:
    """A cutaway must show what is actually being said at its own time. Otherwise keep the synced replay."""
    live = [a for a in tl.audio if a.kind == "live"]
    replay_ids = {a.asset_id for a in live}
    video = list(tl.video)
    used = set()
    for index, shot in enumerate(video):
        if shot.asset_id in replay_ids or shot.montage:
            continue
        length = shot.out_ms - shot.in_ms
        end = shot.at_ms + length
        cues = [c for c in tl.captions if c.start_ms < end and shot.at_ms < c.end_ms]
        if not cues:
            continue
        words = " ".join(c.text for c in cues)
        styling = any(word in words for word in ("靴子", "鞋子", "搭配", "配裤", "搭裤"))
        parts = wanted_parts(words.replace("羽绒服", "外套"))
        structural = ("拉链", "纽扣", "袖口", "下摆", "领口", "口袋", "帽子")
        part = next((p for p in structural if p in parts), None)
        candidate = None
        # When she demonstrates an edge of the garment, keep the moving live demonstration for the spotlight.
        if part and part not in ("下摆", "袖口") and not styling and find:
            candidate = _verified_cutaway(shot, [f for f in footage if f[0] not in used], part, words, find)
        if candidate:
            video[index] = candidate
        elif part or styling or not parts or shot.asset_id in used:
            # Use the corresponding audio item's original source time, including the playback tempo.
            anchor = next((a for a in live if a.at_ms - 100 <= shot.at_ms
                           and end <= a.at_ms + (a.out_ms - a.in_ms) / tl.tempo + 100), None)
            if anchor:
                start = max(0, anchor.in_ms + round((shot.at_ms - anchor.at_ms) * tl.tempo))
                video[index] = shot.model_copy(update={"asset_id": anchor.asset_id, "in_ms": start,
                    "out_ms": start + length, "live": True, "speed": tl.tempo, "lift_shadows": False,
                    "room_ms": 0, "smooth": "none", "focus": (0.5, 0.5), "zoom": (1.0, 1.0)})
        if video[index].asset_id not in replay_ids:
            used.add(video[index].asset_id)
    return tl.model_copy(update={"video": video})


def _presenter_ending(ctx, tl: Timeline, product: Product) -> Timeline:
    """End a general wrap-up on a different, sharp full-length view when verified footage exists."""
    last = tl.video[-1]
    if not last.live or not (tl.video[0].montage and not tl.video[0].live):
        return tl
    end = last.at_ms + last.out_ms - last.in_ms
    starts = [
        c.start_ms for c in tl.captions
        if last.at_ms + 900 <= c.start_ms and 1900 <= end - c.start_ms <= 3100
        and not wanted_parts(c.text) & {"袖口", "下摆", "拉链", "纽扣", "口袋", "领口"}
    ]
    if not starts:
        return tl
    start = min(starts, key=lambda at: abs(end - at - 2500))
    if any(wanted_parts(c.text) & {"袖口", "下摆", "拉链", "纽扣", "口袋", "领口"}
           for c in tl.captions if c.start_ms >= start):
        return tl
    live = next((a for a in reversed(tl.audio) if a.kind == "live"), None)
    if not live:
        return tl
    used = [(v.asset_id, max(0, v.in_ms - 1000), v.in_ms + round((v.out_ms - v.in_ms) * v.speed) + 1000)
            for v in tl.video if not v.live]
    found = _presenter_opening(ctx, product, live, end - start, 1, used)
    if not found:
        return tl
    clip, _ = found[0]
    shorter = last.model_copy(update={"out_ms": last.in_ms + start - last.at_ms})
    ending = last.model_copy(update={"asset_id": clip.asset_id, "in_ms": clip.in_ms, "out_ms": clip.out_ms,
        "at_ms": start, "speed": 1.0, "live": False, "room_ms": 0, "smooth": "none",
        "zoom": (1.03, 1.03), "focus": (0.5, 0.6), "frame": None, "focus_windows": [], "punch": False})
    return tl.model_copy(update={"video": [*tl.video[:-1], shorter, ending]})


def _verified_cutaway(shot, footage, part, words, find, *, corner_frame: bool = False):
    length = shot.out_ms - shot.in_ms
    options = _detail_insert_options(shot, footage, part)
    asks = [(offered.asset_id, offered.in_ms + round(length * offered.speed * f), part, words)
            for offered in options for f in (0.24, 0.76)]
    if not asks:
        return None
    boxes = find(asks)
    # A moving detail is fine in an insert. Fixed spotlights have their own stability check.
    for n, offered in enumerate(options):
        pair = boxes[2 * n:2 * n + 2]
        if not all(_legible_detail(box) for box in pair):
            continue
        if corner_frame and part in ("拉链", "纽扣", "扣子", "门襟"):
            held = _held(pair[0], pair[1])
            if held is None and pair[0] and pair[1]:
                # Hands moving slightly on a zipper/button close-up: union the two legible boxes if reasonably close.
                cx0, cy0 = (pair[0][0] + pair[0][2]) / 2, (pair[0][1] + pair[0][3]) / 2
                cx1, cy1 = (pair[1][0] + pair[1][2]) / 2, (pair[1][1] + pair[1][3]) / 2
                if abs(cx0 - cx1) <= 0.25 and abs(cy0 - cy1) <= 0.25:
                    held = (min(pair[0][0], pair[1][0]), min(pair[0][1], pair[1][1]),
                            max(pair[0][2], pair[1][2]), max(pair[0][3], pair[1][3]))
            if held:
                w, h = held[2] - held[0], held[3] - held[1]
                if 0.12 <= w <= 0.78 and 0.08 <= h <= 0.50:
                    frame = (round((held[0] + held[2]) / 2, 3), round((held[1] + held[3]) / 2, 3),
                             round(min(w + 0.04, 0.80), 3), round(min(h + 0.04, 0.52), 3))
                    return offered.model_copy(update={"frame": frame, "frame_style": "corners"})
        return offered
    return None


def _add_hardware_insert(tl: Timeline, footage, find) -> Timeline:
    """Show a confirmed fastening close-up on its spoken phrase, preserving the surrounding replay."""
    for part in ("磁吸扣", "拉链"):
        tl = _insert_hardware(tl, footage, find, part)
    return tl


def _insert_hardware(tl: Timeline, footage, find, part: str) -> Timeline:
    in_use = {picture.asset_id for picture in tl.video if not picture.live}
    footage = [row for row in footage if row[0] not in in_use]
    for i, picture in enumerate(tl.video[1:-1], 1):
        if not picture.live or picture.frame or picture.focus_windows:
            continue
        end = picture.at_ms + picture.out_ms - picture.in_ms
        for c in tl.captions:
            if not picture.at_ms <= c.start_ms < c.end_ms <= end:
                continue
            if part not in c.text and not (part == "磁吸扣" and "扣" in c.text and "吸" in c.text):
                continue
            start = picture.at_ms if c.start_ms - picture.at_ms < 450 else c.start_ms
            stop = c.end_ms
            later = next((x for x in tl.captions
                          if part == "磁吸扣" and stop <= x.start_ms <= stop + 100 and "吸" in x.text), None)
            if later and later.end_ms <= min(start + 2400, end):
                stop = later.end_ms
            if stop - start < 1250 or 0 < start - picture.at_ms < 900 or 0 < end - stop < 900:
                continue

            def piece(a, b):
                begin = picture.in_ms + round((a - picture.at_ms) * picture.speed)
                return picture.model_copy(update={"at_ms": a, "in_ms": begin, "out_ms": begin + b - a})

            chosen = _verified_cutaway(piece(start, stop), footage, part, c.text, find,
                                       corner_frame=(part == "拉链"))
            if not chosen:
                continue
            chosen = chosen.model_copy(update={"live": False, "lift_shadows": True, "punch": False})
            replacement = ([piece(picture.at_ms, start)] if start > picture.at_ms else []) + [chosen]
            if stop < end:
                replacement.append(piece(stop, end))
            return tl.model_copy(update={"video": [*tl.video[:i], *replacement, *tl.video[i + 1:]]})
    return tl


def _break_long_live(ctx: RunContext, tl: Timeline, product: Product, footage, find) -> Timeline:
    """Break long unbroken live-talking stretches (>= 4.2 s) with phrase-aligned product or presenter B-roll."""
    live_audio = next((a for a in tl.audio if a.kind == "live"), None)
    if not live_audio or len(tl.video) < 2:
        return tl
    total_ms = sum(v.out_ms - v.in_ms for v in tl.video) or 1
    min_live_ms = round(total_ms * max(ctx.rules.bar.min_anchor_share + 0.07, 0.42))
    inserted = 0
    while inserted < 2:
        live_ms = sum(v.out_ms - v.in_ms for v in tl.video if v.live)
        if live_ms - 1800 < min_live_ms:
            break
        # Find contiguous live runs after the opening shot.
        runs: list[list[int]] = []
        for idx in range(1, len(tl.video)):
            if tl.video[idx].live and not tl.video[idx].frame and not tl.video[idx].focus_windows:
                if runs and runs[-1][-1] == idx - 1:
                    runs[-1].append(idx)
                else:
                    runs.append([idx])
        best_run = None
        for run in runs:
            run_start = tl.video[run[0]].at_ms
            last_v = tl.video[run[-1]]
            run_end = last_v.at_ms + last_v.out_ms - last_v.in_ms
            if run_end - run_start >= 4200:
                best_run = (run, run_start, run_end)
                break
        if not best_run:
            break
        run, run_start, run_end = best_run
        mid_target = (run_start + run_end) // 2
        # Pick a phrase-aligned window (1.8-2.8 s) inside one live item of this run, away from 下摆/袖口 demos.
        candidates = []
        for idx in run:
            v = tl.video[idx]
            v_end = v.at_ms + v.out_ms - v.in_ms
            cues = [c for c in tl.captions if v.at_ms <= c.start_ms and c.end_ms <= v_end]
            for i, c0 in enumerate(cues):
                for c1 in cues[i:]:
                    dur = c1.end_ms - c0.start_ms
                    if dur < 1700:
                        continue
                    if dur > 2800:
                        break
                    start, stop = c0.start_ms, c1.end_ms
                    if start - v.at_ms < 400:
                        start = v.at_ms
                    if v_end - stop < 400:
                        stop = v_end
                    if (0 < start - v.at_ms < 900) or (0 < v_end - stop < 900):
                        continue
                    text = " ".join(c.text for c in cues if start <= c.start_ms < stop)
                    if any(w in text for w in ("下摆", "袖口", "防风")):
                        continue
                    dist = abs((start + stop) // 2 - mid_target)
                    candidates.append((dist, idx, start, stop, text))
        if not candidates:
            break
        candidates.sort(key=lambda x: x[0])
        in_use_assets = {v.asset_id for v in tl.video if not v.live}
        used_ranges = [(v.asset_id, max(0, v.in_ms - 1000),
                        v.in_ms + round((v.out_ms - v.in_ms) * v.speed) + 1000)
                       for v in tl.video if not v.live]
        placed = False
        for _, idx, start, stop, text in candidates[:4]:
            v = tl.video[idx]
            v_end = v.at_ms + v.out_ms - v.in_ms
            dur = stop - start

            def piece(a, b, pic=v):
                begin = pic.in_ms + round((a - pic.at_ms) * pic.speed)
                return pic.model_copy(update={"at_ms": a, "in_ms": begin, "out_ms": begin + b - a})

            chosen = None
            parts = wanted_parts(text.replace("羽绒服", "外套"))
            part = next((p for p in ("毛领", "领口", "口袋", "帽子") if p in parts), None)
            if part and find:
                chosen = _verified_cutaway(piece(start, stop),
                                           [f for f in footage if f[0] not in in_use_assets],
                                           part, text, find)
                if chosen:
                    chosen = chosen.model_copy(update={"live": False, "lift_shadows": True, "punch": False})
            if not chosen:
                # Prefer a presenter asset not already used in opening/ending for visual variety.
                prefer_unused = used_ranges + [(a, 0, 10_000_000) for a in in_use_assets]
                found = (_presenter_opening(ctx, product, live_audio, dur, 1, prefer_unused)
                         or _presenter_opening(ctx, product, live_audio, dur, 1, used_ranges))
                if found:
                    clip, _ = found[0]
                    chosen = v.model_copy(update={
                        "asset_id": clip.asset_id, "in_ms": clip.in_ms, "out_ms": clip.out_ms,
                        "at_ms": start, "speed": 1.0, "live": False, "lift_shadows": True,
                        "room_ms": 0, "smooth": "none", "zoom": (1.0, 1.0), "focus": (0.5, 0.53),
                        "frame": None, "focus_windows": [], "punch": False,
                    })
            if not chosen:
                continue
            replacement = ([piece(v.at_ms, start)] if start > v.at_ms else []) + [chosen]
            if stop < v_end:
                replacement.append(piece(stop, v_end))
            tl = tl.model_copy(update={"video": [*tl.video[:idx], *replacement, *tl.video[idx + 1:]]})
            inserted += 1
            placed = True
            break
        if not placed:
            break
    return tl


def _legible_detail(box) -> bool:
    if not box:
        return False
    left, top, right, bottom = box
    return 0.12 <= right - left <= 0.83 and 0.055 <= bottom - top <= 0.64


def _detail_insert_options(shot: VideoItem, footage, part: str) -> list[VideoItem]:
    """Probe actual detail shots, even if their catalog part labels were incomplete."""
    from ..workers.pilot import _same_color

    length = shot.out_ms - shot.in_ms
    color = next((tag.color for asset, tag in footage if asset == shot.asset_id and tag.color), None)
    nearby = [f for f in footage if f[1].quality != "bad" and f[1].shot_type in
              ("detail_fit", "detail_fabric", "flat_lay", "hanging")
              and (not color or (f[1].color and _same_color(color, f[1].color)))]
    nearby.sort(key=lambda f: (f[1].shot_type == "hanging", part not in f[1].parts,
                               f[0] != shot.asset_id, f[0]))
    options = []
    for path, tagged in nearby:
        # Intake usually probes after the first second. The visual check below verifies frames from the offered range.
        start = max(0, tagged.start_ms - 1000)
        rate = min(1.0, (tagged.end_ms - start - 50) / length)
        if rate < 0.80:
            continue
        options.append(shot.model_copy(update={"asset_id": path, "in_ms": start, "out_ms": start + length,
            "speed": rate, "room_ms": 0, "smooth": "none", "zoom": (1.0, 1.0), "focus": (0.5, 0.5)}))
        if len(options) == 6:
            break
    return options


def _verified_swatches(ctx, tl, product, tags, footage, find, *, allow_mid: bool = False) -> list[Overlay]:
    """Return opening swatch (all modes) or up to 2 color-matched mid-video swatches in material mode."""
    first = _verified_swatch(ctx, tl, product, tags, footage, find)
    if first is not None or not allow_mid or not product.colors:
        return [first] if first is not None else []
    from ..workers.pilot import _same_color

    swatches: list[Overlay] = []
    seen_colors: list[str] = []
    last_at = -4000
    for shot in tl.video:
        shot_end = shot.at_ms + shot.out_ms - shot.in_ms
        if shot_end - shot.at_ms < 1400 or shot.frame or shot.focus_windows:
            continue
        for cue in tl.captions:
            if not (shot.at_ms <= cue.start_ms < shot_end - 700):
                continue
            spoken = named_color(cue.text, product.colors)
            if not spoken or any(_same_color(spoken, prev) for prev in seen_colors):
                continue
            if cue.start_ms - last_at < 3500:
                continue
            at = shot.in_ms + round((cue.start_ms - shot.at_ms + 450) * shot.speed)
            filed = any(asset == shot.asset_id and segment.start_ms - 1000 <= at <= segment.end_ms
                        and segment.quality != "bad" and segment.color and _same_color(spoken, segment.color)
                        for asset, segment in footage)
            if not filed:
                continue
            target = "外层衣身面料的纯色区域（用于取色，排除毛领、皮肤、内搭、高光和背景）"
            box, = find([(shot.asset_id, at, target, cue.text)])
            rgb = _sample_swatch(ctx.frames.still, shot.asset_id, at, box)
            if rgb:
                start_ms = max(cue.start_ms, shot.at_ms + 150)
                end_ms = min(shot_end - 120, max(cue.end_ms, start_ms + 1600))
                if end_ms - start_ms >= 900:
                    swatches.append(Overlay(kind="swatch", text=spoken, accent=rgb, x=852, y=955, size=53,
                                            start_ms=start_ms, end_ms=end_ms))
                    seen_colors.append(spoken)
                    last_at = start_ms
                    break
        if len(swatches) >= 2:
            break
    return swatches


def _verified_swatch(ctx, tl, product, tags, footage, find):
    """An early color cue only gets a swatch when the selected opening confirms the variant."""
    from ..workers.pilot import _same_color

    shot = tl.video[0]
    end = min(shot.at_ms + shot.out_ms - shot.in_ms, 4500)
    for cue in tl.captions:
        spoken = named_color(cue.text, product.colors)
        if not spoken and any(k in cue.text for k in ("颜色", "调色", "显白")) and product.colors:
            only = product.colors[0]
            if all(_same_color(only, alias) for alias in product.colors):
                spoken = only
        if not spoken or cue.start_ms >= end - 700:
            continue
        at = shot.in_ms + round((cue.start_ms - shot.at_ms + 450) * shot.speed)
        tagged = any(t.asset_id == shot.asset_id and t.same_item == "yes" and t.product_visible == "clear"
                     and t.color and _same_color(spoken, t.color) and abs(t.at_ms - at) <= 1200 for t in tags)
        filed = any(asset == shot.asset_id and segment.start_ms - 1000 <= at <= segment.end_ms
                    and segment.quality != "bad" and segment.color and _same_color(spoken, segment.color)
                    for asset, segment in footage)
        presenter_footage = getattr(ctx.catalog, "presenter_footage", lambda _: [])
        presenter = (shot.asset_id in presenter_footage(product.name) and bool(product.colors)
                     and all(_same_color(spoken, color) for color in product.colors))
        if not (tagged or filed or presenter):
            continue
        target = "外层衣身面料的纯色区域（用于取色，排除毛领、皮肤、内搭、高光和背景）"
        box, = find([(shot.asset_id, at, target, cue.text)])
        rgb = _sample_swatch(ctx.frames.still, shot.asset_id, at, box)
        if rgb:
            start_ms = max(cue.start_ms, 450) if end >= 2200 else cue.start_ms
            end_ms = min(end - 200 if end >= 2200 else end, max(cue.end_ms, start_ms + 1700))
            return Overlay(kind="swatch", text=spoken, accent=rgb, x=852, y=955, size=53,
                           start_ms=start_ms, end_ms=end_ms)
        return None
    return None


def _sample_swatch(still, asset, at, box):
    if not box or len(box) != 4:
        return None
    from subprocess import SubprocessError

    import numpy as np
    from PIL import Image

    try:
        with Image.open(still(asset, at)) as image:
            pixels = np.asarray(image.convert("RGB"))
    except (OSError, ValueError, SubprocessError):
        return None
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return None
    h, w = pixels.shape[:2]
    margin_x, margin_y = (right - left) * 0.24, (bottom - top) * 0.24
    patch = pixels[round((top + margin_y) * h):round((bottom - margin_y) * h),
                   round((left + margin_x) * w):round((right - margin_x) * w)].reshape(-1, 3)
    if len(patch) < 24 or np.max(np.percentile(patch, 85, axis=0) - np.percentile(patch, 15, axis=0)) > 42:
        return None
    return "#%02X%02X%02X" % tuple(np.median(patch, axis=0).astype(int))


OPENING_LOOKS = ("look_half", "look_full", "detail_match", "detail_fit")  # the piece on her, not a fabric close-up
OPENING_TRIES = 12  # start points tried for a sharp first frame
OPENING_PICTURE_MS = 3000
OPENING_LEAST_MS = 1000  # of the opening picture, at most, taken from where the piece shows
TAG_GAP_MS = 3000  # frames tagged this close together are one run (look: one every 2 s)
OPENING_REST_MS = 1200  # what is left of the old opening picture after the new one: shorter is a flash, so none


def opening_shows_it(tl: Timeline, tags: list, sharp=None) -> Timeline:
    """The opening picture (and so the cover) where the piece itself is clearly seen. She often talks about it with a
    jacket over it (一帘竹吟, 2026-12-07: the blouse hidden under an olive jacket in the opening and the cover): its
    first seconds then come from the nearest moment of the same replay the look step tagged as showing it clearly,
    starting on a sharp frame (`sharp(asset, ms)`, the quality check's own test: she moves a lot there)."""
    if not tl.video or not tags:
        return tl
    first = tl.video[0]
    mine = sorted((t for t in tags if t.asset_id == first.asset_id), key=lambda t: t.at_ms)

    def shows(t) -> bool:  # not sitting: a coat bunched up on a chair isn't how it looks (人间晚秋, 2026-12-08)
        return (t.product_visible == "clear" and t.same_item == "yes" and t.shot_type in OPENING_LOOKS
                and not (t.action and "坐" in t.action))

    def full(t) -> bool:  # her standing in it head to foot: the editors' opening
        return shows(t) and t.shot_type == "look_full"

    s = first.speed or 1.0
    span = round((first.out_ms - first.in_ms) * s)  # of the replay
    seen = [t for t in mine if first.in_ms - TAG_GAP_MS // 2 <= t.at_ms <= first.in_ms + span]
    # the plan's own head-to-foot opening stays (亦安时予, 2026-12-09: her 「正面站立」 was swapped for a half-length
    # moment of her fiddling with the price tag, as only one tag of three there said full length)
    if any(map(full, seen)) or (seen and sum(map(shows, seen)) * 2 >= len(seen)):  # not looked at is no proof
        return tl  # (一帘竹吟, 2026-12-07)
    runs: list[list] = []
    for t in mine:
        if not shows(t):
            continue
        if runs and t.at_ms - runs[-1][-1].at_ms <= TAG_GAP_MS:
            runs[-1].append(t)
        else:
            runs.append([t])
    k = min(first.out_ms - first.in_ms, OPENING_PICTURE_MS)  # of the video
    if k < first.out_ms - first.in_ms:  # back to her own picture where a line of hers ends, not inside one (一帘竹吟,
        ends = sorted({a.at_ms + round((a.out_ms - a.in_ms) / (tl.tempo or 1.0)) - first.at_ms  # 2026-12-08: at 2.5 s)
                       for a in tl.audio if a.kind == "live"})
        inside = [e for e in ends if OPENING_LEAST_MS <= e < first.out_ms - first.in_ms]
        if inside:
            k = max([e for e in inside if e <= k], default=min(inside))
    whole = first.out_ms - first.in_ms
    if 0 < whole - k < OPENING_REST_MS:  # no flash of the old picture after it (亦安时予, 2026-12-09: 0.4 s)
        k = whole
    need = round(k * s)
    # head to foot first, then the nearest
    starts = sorted(((t.at_ms, any(map(full, r))) for r in runs for t in r
                     if r[-1].at_ms + TAG_GAP_MS // 2 - t.at_ms >= need),
                    key=lambda x: (not x[1], abs(x[0] - first.in_ms)))
    a = next((ms for ms, _ in starts[:OPENING_TRIES] if sharp is None or sharp(first.asset_id, ms)), None)
    if a is None:
        return tl
    z0, z1 = first.zoom  # the opening's move stays with the opening picture; the picture after it holds
    shown = first.model_copy(update={"in_ms": a, "out_ms": a + k, "room_ms": 0, "focus": (0.5, 0.5), "frame": None,
                                     "zoom": (z0, z1)})
    rest = [] if k >= whole else [first.model_copy(update={
        "in_ms": first.in_ms + need, "out_ms": first.in_ms + need + whole - k,
        "at_ms": first.at_ms + k, "punch": False, "zoom": (z1, z1)})]
    return tl.model_copy(update={"video": [shown, *rest, *tl.video[1:]]})


def _sharp(ctx: RunContext):
    clear = getattr(ctx.frames, "clear", None)
    if clear is None:
        return None

    def sharp(asset: str, ms: int) -> bool:
        try:
            return bool(clear(asset, ms))
        except Exception:  # noqa: BLE001  unreadable: not this one
            return False

    return sharp


TEMPO_MARGIN_MS = 800  # over the shortest allowed length, for the cuts and pauses that come after


def fitted_tempo(ctx: RunContext, req, tl: Timeline) -> float:
    """Her pace for this video: limits.tempo, or slower (down to limits.min_tempo) when the narration would come out
    under the shortest allowed length at that pace."""
    shortest = req.options.target_ms[0] * ctx.rules.bar.min_length_share + TEMPO_MARGIN_MS
    if ctx.rules.showcase_packaging:
        shortest = max(shortest, min(req.options.target_ms[1], req.options.target_ms[0] + 1000))
    natural = tl.duration_ms / shortest  # the pace that lands exactly on the shortest length
    return round(max(min(ctx.limits.tempo, natural), min(ctx.limits.min_tempo, ctx.limits.tempo)), 3)


def on_screen_host(ctx: RunContext, product, plan):
    """The product with `anchor` set to whoever is on screen: the host of the replay most of her lines come from
    (rules.replay_hosts, longest matching prefix), else the product sheet's."""
    from collections import Counter

    used = Counter(s.speech.asset_id for s in plan.shots if s.speech and s.speech.kind == "live")
    if not used:
        return product
    asset = used.most_common(1)[0][0]
    match = max((p for p in ctx.rules.replay_hosts if asset.startswith(p)), key=len, default=None)
    if match is None or ctx.rules.replay_hosts[match] == product.anchor:
        return product
    return product.model_copy(update={"anchor": ctx.rules.replay_hosts[match]})


STICKER = {"x": 175, "bottom": 1390, "height": 470}  # left of her, above the captions (the reference edits)
STICKER_NEAR_MS = 600_000  # her full-length moments this near her lines (the outfit check rejects another outfit)
STICKER_TRIES = 10


def with_sticker(ctx: RunContext, tl: Timeline) -> Timeline:
    """The editors' outfit sticker: a small still of her whole figure in the outfit beside the picture, from after the
    opening shot to the end (all three reference edits have one). Its moments are her full-length runs near her lines
    (frames.full_length), longest first; the renderer cuts the first that shows her whole figure, or leaves it out."""
    from ..contracts.timeline import Cutout

    full = getattr(ctx.frames, "full_length", None)
    live = [a for a in tl.audio if a.kind == "live"]
    if full is None or not live or not tl.video:
        return tl
    asset = max({a.asset_id for a in live}, key=lambda x: sum(a.out_ms - a.in_ms for a in live if a.asset_id == x))
    mine = [a for a in live if a.asset_id == asset]
    lo, hi = min(a.in_ms for a in mine), max(a.out_ms for a in mine)
    try:
        runs = full(asset, max(0, lo - STICKER_NEAR_MS), hi + STICKER_NEAR_MS)
    except Exception:  # noqa: BLE001
        return tl
    def away(r):  # 0 inside her lines' span, else how far from it: the nearer, the likelier the same outfit
        mid = (r[0] + r[1]) // 2
        return 0 if lo <= mid <= hi else min(abs(mid - lo), abs(mid - hi))

    runs = sorted(runs, key=lambda r: (away(r), -(r[1] - r[0])))[:STICKER_TRIES]
    if not runs:
        return tl
    moments = [(a + b) // 2 for a, b in runs]
    talking = max(mine, key=lambda a: a.out_ms - a.in_ms)  # her longest line: she has the product on
    start = tl.video[1].at_ms if len(tl.video) > 1 else 0  # after the opening shot
    end = max(start + 1000, tl.duration_ms - 300)
    cut = Cutout(asset_id=asset, in_ms=moments[0], other_ms=moments[1:], plate_ms=0, at_ms=start, end_ms=end,
                 still=True, outfit_ms=(talking.in_ms + talking.out_ms) // 2, **STICKER)
    return tl.model_copy(update={"cutouts": [*tl.cutouts, cut]})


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


def still_said(flag: str, plan: Plan) -> bool:
    """Is the line a `narration:` flag is about still in the video? Flags of a replay that was tried and given up
    stayed, and failed a video for lines it doesn't have (人间晚秋, 2026-12-03: 「裤子休闲就配休闲鞋…」 from a
    replay left behind). Flags that name no line (narration_unreviewed:…) always count."""
    if not flag.startswith("narration:"):
        return True
    head = re.sub(r"[\s,，。.!！?？、]", "", flag.partition(":")[2].partition("：")[0])
    said = [re.sub(r"[\s,，。.!！?？、]", "", s.line or "") for s in plan.shots]
    return not head or any(head[:8] in x for x in said)


QUIET_DB = -32.0  # dBFS: her room between words is about -40, her voice about -17
CUT_NEAR_MS = 200
_EDGE_NOTE = re.compile(r"^(开头|结尾)少了「(.+)」$")
_UNSAID_NOTE = re.compile(r"^字幕里的「(.+)」没有说$")
_EXTRA_NOTE = re.compile(r"^(开头|结尾)多出「(.+)」$")


def _just_an_answer(words: str) -> bool:
    from ..agents.cut import ANSWERS, _bare

    return _bare(words) in ANSWERS


def _verified(ctx: RunContext, tl: Timeline, line: tuple[int, int, str], note: str) -> str:
    """The final listen's note on a line without what the sound itself rules out (寒屿清川, 一帘竹吟, 2026-12-08: a short
    「看」 heard as 「哼」 and a fast 「这种小小的」 failed videos whose words are all there):
    - a word 「少了」 at a cut that falls in her silence: nothing was said there to cut into;
    - words 「没有说」 that no cut is near: the video carries her voice unbroken between cuts, so they are in it.
    A note the sound can't check stays; "" when nothing is left."""
    loud = getattr(ctx.asr, "loudness", None)
    live = sorted((a for a in tl.audio if a.kind == "live"), key=lambda a: a.at_ms)
    tempo = tl.tempo or 1.0

    def end_of(a):
        return a.at_ms + (a.out_ms - a.in_ms) / tempo

    cuts = [end_of(p) for p, q in zip(live, live[1:]) if p.asset_id != q.asset_id or abs(p.out_ms - q.in_ms) > 20]
    cuts += [a.at_ms for a in live if a.fade_in]

    def quiet(asset, a_ms, b_ms) -> bool:
        try:
            db = loud(asset, a_ms, b_ms) if loud else None
        except Exception:  # noqa: BLE001
            return False
        return db is not None and db <= QUIET_DB

    start, end, text = line
    kept = []
    for part in [x for x in note.split("；") if x]:
        if m := _EDGE_NOTE.match(part):
            if m.group(1) == "开头":
                a = min(live, key=lambda x: abs(x.at_ms - start), default=None)
                if a and abs(a.at_ms - start) < 300 and quiet(a.asset_id, a.in_ms - 80, a.in_ms + 20):
                    continue
            else:
                a = min(live, key=lambda x: abs(end_of(x) - end), default=None)
                if a and abs(end_of(a) - end) < 300 and quiet(a.asset_id, a.out_ms - 20, a.out_ms + 80):
                    continue
        elif (m := _EXTRA_NOTE.match(part)) and _just_an_answer(m.group(2)):
            continue  # a bare 「对」 in her running speech, left off the captions (人间晚秋, 2026-12-08: 「…很好看呢，对，
            # 就这个颜色」; the editors' cuts keep 「对呀」 too): not a cut gone wrong
        elif m := _UNSAID_NOTE.match(part):
            words = re.sub(r"[\s，。！？、,.!?]", "", m.group(1))
            caps = [c for c in tl.captions if start - 60 <= c.start_ms < end]
            said = "".join(re.sub(r"[\s，。！？、,.!?]", "", c.text) for c in caps)
            at = said.find(words)
            if at >= 0:
                n, span = 0, []
                for c in caps:
                    t = re.sub(r"[\s，。！？、,.!?]", "", c.text)
                    if n < at + len(words) and at < n + len(t):
                        span.append(c)
                    n += len(t)
                if span and not any(span[0].start_ms - CUT_NEAR_MS <= x <= span[-1].end_ms + CUT_NEAR_MS
                                    for x in cuts):
                    continue
        kept.append(part)
    return "；".join(kept)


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

    def pauses(asset: str, start: int, end: int, edges: bool = False) -> list[tuple[int, int]]:
        found = stops(asset, [(max(0, start - 400), end + 400)])  # edges: also the quiet at the line's ends (join_quiet)
        return found if edges else [(a, b) for a, b in found if a > start and b < end]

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
    result = ctx.renderer.render(timeline, previous)
    out = {"render": ctx.store.put("render", result)}
    cover = getattr(ctx.renderer, "cover", None)
    if timeline.finished and cover:  # the picture to publish it with (workers/cover.py); none is no failure
        try:
            cover(timeline, request(ctx, state).product.name)
        except Exception as e:  # noqa: BLE001
            out["flags"] = [f"cover_failed:{type(e).__name__}"]
    return out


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
                if wrong:  # heard again: one hearing varies, and a line dropped for nothing cut 红蔷迷梦 to 28 s once
                    again = listen(result.path, [lines[k] for k in wrong])  # and not the next time (2026-12-04)
                    wrong = [k for k, r in zip(wrong, again, strict=True) if r["status"] != "ok"]
                for k in list(wrong):  # what the sound itself rules out (a cut in silence, words no cut is near)
                    note = _verified(ctx, timeline, lines[k], found[k]["note"] or "")
                    if note:
                        found[k] = {**found[k], "note": note}
                    else:
                        wrong.remove(k)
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
                   for f in dict.fromkeys(state.get("flags", [])) if f.startswith(("narration:", "narration_unreviewed:"))
                   and still_said(f, plan)]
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
    cover = PurePosixPath(result.path.replace("\\", "/")).with_name(f"cover_v{timeline.version}.jpg")
    has_cover = getattr(ctx.renderer, "has", None)  # the render step writes it there (workers/pilot.cover)
    delivery = Delivery(run_id=req.run_id, video_path=result.path, plan_version=timeline.plan_version,
                        timeline_version=timeline.version, qc_passed=report.passed, waived=waived,
                        cover_path=str(cover) if has_cover and has_cover(str(cover)) else None)
    return {"delivery": ctx.store.put("delivery", delivery), "status": "done"}
