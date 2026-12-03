"""Interfaces for long-running media work: ASR, frame sampling, TTS, rendering, measuring.

Nodes call these interfaces, never ffmpeg or Whisper directly. Today an implementation runs the
work in-process (and blocks the node). Later the same interface can submit a job to a GPU worker
queue and wait for it, without changing the graph. That is the answer to the brief's question 3.
"""
from typing import Protocol

from ..contracts import (
    AssetRange, AudioItem, Measured, Product, ProductBlocks, RenderResult, ScriptLine, SourceVideo, TimeRange,
    Timeline, Transcript,
)
from ..agents.vision import Frame


class ASR(Protocol):
    def transcribe(self, asset_id: str, window: TimeRange | None = None) -> Transcript:
        """Line-level transcript. Cached by asset hash + window (about 8 min per hour of footage)."""
        ...

    def clauses(self, asset_id: str, ranges: list[TimeRange]) -> Transcript:
        """Re-transcribe only these ranges with word timestamps and split into clauses."""
        ...

    def speech_bounds(self, asset_id: str, first_start: int, last_end: int, prev_end: int | None,
                      next_start: int | None) -> tuple[int, int]:
        """(start, end) of a quote's sound, read from the audio: just before the voice's onset (never
        into the previous words) and after the last syllable has died away (or, where the anchor runs
        straight on, at the softest moment before the next words)."""
        ...

    def loudness(self, asset_id: str, start_ms: int, end_ms: int) -> float | None:
        """RMS level of this stretch in dBFS; None when it can't be read."""
        ...

    def check_edges(self, jobs: list[dict]) -> list[dict]:
        """Listen to each cut {asset, start, end, line} and say where it should start and end to sound like its
        line: [{start, end, status, note}] (clipflow/edges.py)."""
        ...

    def quietest(self, asset_id: str, start_ms: int, end_ms: int) -> int:
        """The quietest moment (10 ms resolution) of the audio in this window: where a cut sounds
        natural. Word timestamps are off by tens of milliseconds; the audio is not."""
        ...


class FrameSampler(Protocol):
    def sample(self, asset_id: str, ranges: list[TimeRange], every_ms: int) -> list[Frame]: ...

    def absent(self, asset_id: str, start_ms: int, end_ms: int, min_ms: int | None = None) -> list[tuple[int, int]]:
        """Stretches of this window where nobody is in the picture (the anchor bent down out of
        frame, walked off): [(start_ms, end_ms)], empty when someone is in view throughout. The
        vision tags come every 2 s and miss a 2 s absence; this looks 4 times a second, no model."""
        ...


class TTS(Protocol):
    def speak(self, run_id: str, lines: list[ScriptLine], voice: str | None) -> list[AudioItem]:
        """One clip per line, from the first word to the end of the pause after it (pause_after): the
        lines are laid end to end, so these pauses are the voice-over's only breaths between lines."""
        ...


def pause_after(text: str) -> int:
    """The pause after a line of voice-over, by how it ends: a comma runs on, a full stop breathes, a question or
    an exclamation lets it land. The engine's own silence was the same 0.8 s after every line (2026-12-03), so
    the voice-over read like a list of separate sentences."""
    end = text.rstrip()[-1:] if text.strip() else ""
    if end in "，,、；;：:—":
        return 180
    if end in "？?！!":
        return 420
    return 340


class Renderer(Protocol):
    def render(self, timeline: Timeline, previous: RenderResult | None = None) -> RenderResult:
        """Render the timeline. With `previous`, reuse unchanged shots (partial re-render)."""
        ...

    def measure(self, path: str) -> Measured: ...


class Catalog(Protocol):
    """Product sheets by 款名 (products/<款名>.yaml in the pilot; the product table later)."""

    def get(self, product_id: str) -> Product:
        """Raises KeyError for an unknown product."""
        ...

    def ids(self) -> list[str]:
        """Every product id (款名) in the catalog."""
        ...


class AssetLibrary(Protocol):
    """What ingestion (outside this graph) has filed: replays and product footage, with tags.

    This is the boundary to agree with the architect: `product id → linked replay blocks →
    shot candidates`. The graph only reads it; ingestion fills it on its own schedule.
    """

    def replays_for(self, product: str) -> list[SourceVideo]:
        """Replays ingestion has linked to this product (newest first). Empty = none known."""
        ...

    def linked_blocks(self, product: str, asset_id: str) -> ProductBlocks | None:
        """Blocks ingestion already attributed (and a person confirmed) for this product in this
        replay. None = not attributed yet: locate_product finds them itself."""
        ...

    def find(self, product: str, colors: list[str], shot_type: str | None, min_ms: int) -> list[tuple[str, AssetRange]]:
        """(asset_id, tagged range) candidates, best first."""
        ...

    def reference_images(self, product: str) -> list[str]: ...


class CaseLibrary(Protocol):
    """Top-video breakdowns (爆款拆解素材库, 优秀切片文案库)."""

    def similar(self, category: str, price: float | None, focus: list[str] = (), hook_style: str = "any",
                k: int = 3) -> list[dict]:
        """Cases as {case_id, summary, hook_type}: the category's top videos closest to the focus points."""
        ...

    def hooks(self, category: str, query: str, hook_style: str = "any", k: int = 5) -> list[dict]:
        """Openings of the category's top videos closest to `query`, as {case_id, hook_type, text, gmv},
        best-selling first. Style references for picking an opening, never text to copy."""
        ...
