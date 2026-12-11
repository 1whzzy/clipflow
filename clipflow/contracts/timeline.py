"""The mechanical side: how the plan renders. Only code writes these.

`Timeline` is a pure function of Plan + assets + render settings, so it can always be rebuilt.
"""
from typing import Literal

from pydantic import Field

from .common import Contract, Ms, Part


class Canvas(Part):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    # -12: the shop's own finished videos measured -12.4 / -11.9 LUFS; ours at -14 sounded quieter
    lufs: float = -12.0
    # silence between words (clipflow/audio_cut.py gate). Off: the reference videos are NOT silent between
    # words (the 2026-11-30 measurement that said so had counted their end cards), and hard holes in the
    # room sound stand out more than a soft join
    voice_gate: bool = False


class FocusWindow(Part):
    start_ms: Ms  # offset from the start of its finished picture
    end_ms: Ms
    box: tuple[float, float, float, float]


class VideoItem(Part):
    shot_seq: int
    asset_id: str
    in_ms: Ms
    out_ms: Ms
    at_ms: Ms  # position on the timeline
    fit: Literal["cover", "contain"] = "cover"
    room_ms: Ms = 0  # usable footage after out_ms (a replay picture played slightly faster needs it)
    # the finish (clipflow/finish.py); the defaults are the plain picture
    live: bool = False  # from the replay
    lift_shadows: bool = False  # mild tonal lift on dark product footage
    zoom: tuple[float, float] = (1.0, 1.0)  # at its start and end
    focus: tuple[float, float] = (0.5, 0.5)  # what the zoom is centred on, as shares of the frame
    punch: bool = False  # a short settle at its start (a new section)
    montage: bool = False  # the opening's pictures of the product worn: they cut on their own beat, not on the words
    smooth: Literal["none", "speed", "interpolate"] = "none"
    speed: float = 1.0  # how much faster than it happened it is played
    frame: tuple[float, float, float, float] | None = None  # (centre x, y, width, height): sharp in here, blurred around
    frame_style: Literal["corners", "spotlight"] = "corners"
    focus_windows: list[FocusWindow] = []  # transient focus effects on a continuous picture


class AudioItem(Part):
    kind: Literal["live", "voice", "bgm", "sfx"]
    asset_id: str
    in_ms: Ms
    out_ms: Ms
    at_ms: Ms
    gain_db: float = 0.0
    # a short fade where the words start and stop; off where one shot's words continue into its next
    # picture (a cutaway), or the sound would dip mid-sentence
    fade_in: bool = True
    fade_out: bool = True


class Caption(Part):
    start_ms: Ms
    end_ms: Ms
    text: str
    position: Literal["bottom", "top"] = "bottom"  # top while the product fills the lower half


class Overlay(Part):
    """Text over the picture besides the captions: the opening title, the fabric's percentages."""

    # host: the anchor's tag in the top corner (her figure, name, height/weight); progress: the daisy along the bottom
    kind: Literal["title", "subtitle", "number", "label", "note", "host", "progress", "sticker", "watermark", "swatch"]
    text: str
    start_ms: Ms
    end_ms: Ms
    x: int
    y: int
    size: int
    look: str = ""  # how a title is drawn
    accent: str = ""  # the word of it to bring out


class Cutout(Part):
    """She herself, cut out of the replay, small beside the picture (workers/cutout.py)."""

    asset_id: str
    in_ms: Ms
    plate_ms: Ms  # a moment of the same room without her, at least 5 s long
    at_ms: Ms
    end_ms: Ms
    x: int  # the middle of it
    bottom: int
    height: int
    speed: float = 1.0
    # one picture of her, held (the editors' outfit sticker), cut out by the person segmenter (workers/segment.py);
    # `in_ms` first, then `other_ms` in turn, until one gives her whole figure. plate_ms is not used then
    still: bool = False
    other_ms: list[Ms] = []
    outfit_ms: Ms | None = None  # a moment of her in the product (one of her lines): the still must be in the same outfit


class EndCard(Part):
    start_ms: Ms
    end_ms: Ms
    lines: list[str]


class Timeline(Contract):
    run_id: str
    plan_version: int
    version: int = 1
    canvas: Canvas = Canvas()
    video: list[VideoItem] = Field(min_length=1)
    audio: list[AudioItem] = []
    captions: list[Caption] = []
    overlays: list[Overlay] = []
    cutouts: list[Cutout] = []
    tempo: float = 1.0  # her voice is played this much faster; every time here is already the finished one
    finished: bool = False  # the house style (clipflow/finish.py) has been applied
    hide_product_specs: bool = False  # suppress spec text at render time; keep captions for speech QC
    end_card: EndCard | None = None
    fade_out_ms: Ms = 0  # picture and sound fade out over the end of the timeline

    @property
    def duration_ms(self) -> int:
        ends = [v.at_ms + (v.out_ms - v.in_ms) for v in self.video]
        if self.end_card:
            ends.append(self.end_card.end_ms)
        return max(ends)


class VoiceTrack(Contract):
    """tts output: one audio clip per script line, with real durations."""

    run_id: str
    clips: list[AudioItem]


class RenderResult(Contract):
    run_id: str
    timeline_version: int
    path: str
    reused_shots: list[int] = []  # shots taken from the per-shot cache (partial re-render)


class Measured(Part):
    duration_ms: Ms
    fps: float
    width: int
    height: int
    lufs: float | None = None
    peak_db: float | None = None
    frozen_ms: list[Ms] = []  # where the picture stands still or is black for half a second or more


class QCCheck(Part):
    id: str
    severity: Literal["fail", "warn"]
    at_ms: Ms | None = None
    detail: str
    # who can fix a failed check: system = rebuild/re-render automatically; human = the reviewer
    # (e.g. pick footage for an empty shot); admin = a technical fault, the run stops as failed
    fix_by: Literal["system", "human", "admin"] = "admin"


class QCReport(Contract):
    run_id: str
    timeline_version: int
    passed: bool
    checks: list[QCCheck] = []
    measured: Measured
