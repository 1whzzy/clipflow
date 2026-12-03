"""What every node can use besides the state: storage, models, workers, rules, limits.

Passed per run as LangGraph runtime context (`app.invoke(..., context=RunContext(...))`), so
tests swap in fakes and production swaps in real workers without touching the graph.
"""
from dataclasses import dataclass, field

from ..llm import ModelProvider
from ..rules import Rules
from ..storage import ArtifactStore
from ..workers import ASR, TTS, AssetLibrary, CaseLibrary, Catalog, FrameSampler, Renderer


@dataclass(frozen=True)
class Limits:
    review_rounds: int = 1  # automatic reworks before handing the best version to a human. On the real
                            # runs the 1st rework helped and the 2nd never did (once it made the plan worse).
    qc_rounds: int = 2  # qc → rebuild timeline for fixable problems
    video_rounds: int = 5  # human edit rounds on one video (spec 3.3)
    frame_every_ms: int = 2000  # look: one frame every 2 s inside product blocks
    frames_per_call: int = 12
    min_product_ms: int = 60_000  # a replay with less of the product than this: try the next one linked to it
    model_concurrency: int = 6  # parallel model calls per step (relay rate limit; V2.0 §3.4)
    locate_lines_per_call: int = 600  # same chunk size as the prototype (run_job.CHUNK_LINES)
    locate_overlap_lines: int = 30  # neighbouring chunks share this many lines (about a minute of speech)
    phrases: bool = True  # cut in phrases from one short passage, as the published videos are (docs/EDIT_STUDY.md)
    tempo: float = 1.25  # her pace in the finished video (the published ones: 1.2-1.35)
    versions: int = 3  # complete narrations made side by side, the best of which is used (1: just one); 5 until
                       # 2026-12-02: every version is a cut call and is listened to, and the videos took too long
    try_on_opening: bool = True  # the first 3 s show the product worn under the hook, as the shop's editors open
                                 # (2026-12-02); off, or nothing of it worn found: the opening starts on her
    two_picks: bool = True  # ask for two picks at once instead of a second one after the first falls short: one
                            # model call more per video when the first is fine, 20-80 s less when it isn't
    # Speed (target: P95 of 45 s for a standard clip, 2026-11-28)
    rank_footage_with_model: bool = False  # 素材召回 Agent ranks the footage (+6 s); off: code takes the first
                                           # unused candidate (they are already filtered by shot type and colour)
    repick_flagged_lines: bool = False  # a compliance finding on the picked lines → one more pick (+20-60 s);
                                        # off: a flagged middle line is dropped when the cut stays long enough,
                                        # anything else goes to the reviewer as a finding


@dataclass
class RunContext:
    store: ArtifactStore
    models: ModelProvider
    asr: ASR
    frames: FrameSampler
    tts: TTS
    renderer: Renderer
    library: AssetLibrary
    cases: CaseLibrary
    catalog: Catalog
    rules: Rules = field(default_factory=Rules.load)
    limits: Limits = field(default_factory=Limits)
