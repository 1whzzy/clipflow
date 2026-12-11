"""Nodes 8 and 13: the material-mode steps (script → lines; lines → voice)."""
from langgraph.runtime import Runtime

from ..agents import PrepareScriptAgent
from ..agents.script import ScriptTaskInput, to_script_lines
from ..contracts import Plan, ScriptInput, ScriptLines, Speech, VoiceTrack
from ..graph.context import RunContext
from ..graph.state import RunState
from ._util import load, request, rework_notes, trace, warning_flags
from .plan import beat_lengths, cue_starts


def prepare_script(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """8. 脚本生成 Agent (material task). A final script is only split into lines, never reworded."""
    ctx = runtime.context
    req = request(ctx, state)
    script = req.script or ScriptInput(text="", status="draft")  # no script: write a draft from the product sheet
    inp = ScriptTaskInput(product=req.product, script=script, focus=req.options.focus,
                          target_ms=req.options.target_ms, rework_notes=rework_notes(ctx, state, "content"))
    result = PrepareScriptAgent().run_cached(inp, ctx.models, ctx.store)
    return {"script_lines": ctx.store.put("script_lines", to_script_lines(inp, result.output)),
            "trace": [trace("prepare_script", result)], "flags": warning_flags("prepare_script", result)}


def tts(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """13. Voice-over, one clip per line. The real durations replace the estimates in the Plan."""
    ctx = runtime.context
    req = request(ctx, state)
    lines = load(ctx, state, "script_lines", ScriptLines)
    clips = ctx.tts.speak(req.run_id, lines.lines, req.options.voice)
    plan = load(ctx, state, "plan", Plan)
    if len(clips) != len(lines.lines):
        raise RuntimeError(f"TTS returned {len(clips)} clips for {len(lines.lines)} lines")
    # match by line seq, not by position: the plan may have been edited (shots deleted or reordered)
    by_seq = {line.seq: clip for line, clip in zip(lines.lines, clips, strict=True)}
    shots = []
    for s in plan.shots:
        clip = by_seq.get(s.seq)
        if clip is None:
            shots.append(s)
            continue
        speech = Speech(kind="voice", asset_id=clip.asset_id, in_ms=clip.in_ms, out_ms=clip.out_ms)
        dur = clip.out_ms - clip.in_ms
        updates: dict = {"speech": speech, "duration_ms": dur}
        # Re-sync cue timestamps and picture beat lengths to the real TTS duration so cuts stay on phrase edges.
        cue_at = cue_starts(s.caption_cues, dur) if len(s.caption_cues) > 1 else []
        if cue_at:
            updates["cue_at"] = cue_at
        pics = [c for c in (s.clip, *s.cutaways) if c is not None]
        if len(pics) > 1 and dur > 0:
            inner_cues = [t for t in cue_at[1:] if 600 <= t <= dur - 600]
            if len(inner_cues) >= len(pics) - 1:
                # Pick cut points directly from real caption boundaries so no cut ever splits a phrase.
                n_cuts = len(pics) - 1
                cuts: list[int] = []
                for idx in range(1, n_cuts + 1):
                    target = dur * idx / len(pics)
                    pool = [t for t in inner_cues if not cuts or t > cuts[-1]]
                    if not pool:
                        break
                    cuts.append(min(pool, key=lambda t: abs(t - target)))
                edges = [0, *cuts, dur]
                beats = [b - a for a, b in zip(edges, edges[1:], strict=False)]
                pics = pics[:len(beats)]
                resized = [p.model_copy(update={"out_ms": p.in_ms + b}) for p, b in zip(pics, beats, strict=True)]
            else:
                beats = beat_lengths(s.line or s.caption or "", dur, s.caption_cues)
                if len(beats) == len(pics):
                    resized = [p.model_copy(update={"out_ms": p.in_ms + b}) for p, b in zip(pics, beats, strict=True)]
                else:
                    old_total = sum(max(1, p.out_ms - p.in_ms) for p in pics) or 1
                    acc, resized = 0, []
                    for idx, p in enumerate(pics):
                        span = dur - acc if idx == len(pics) - 1 else max(400, round((p.out_ms - p.in_ms) * dur / old_total))
                        resized.append(p.model_copy(update={"out_ms": p.in_ms + span}))
                        acc += span
            updates["clip"] = resized[0]
            updates["cutaways"] = resized[1:]
        shots.append(s.model_copy(update=updates))
    return {"voice": ctx.store.put("voice", VoiceTrack(run_id=req.run_id, clips=clips)),
            "plan": ctx.store.put("plan", plan.model_copy(update={"shots": shots}))}
