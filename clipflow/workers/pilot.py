"""Real workers for the pilot, on this workstation: adapters over the prototype in pilot/scripts/.

Asset ids are file paths relative to the repo root (e.g. "material/11.10/26_11_10 11_27 (2).mp4").
That is enough for one workstation; a media table with stable ids replaces it later.

What each adapter reuses from the prototype:
- ASR: transcribe.py via run_job.ensure_transcript / ensure_words (cached in pilot/work/<video>/).
- Frames: vision.extract_frame on the same 2-second grid, so cached frames are reused.
- Library + references: the prototype's tags of the product shots (pilot/work/_shots/<folder>/vision.json)
  stand in for what ingestion will provide.
- Renderer: ffmpeg directly from the Timeline (per-shot parts cached → partial re-render), captions
  as ASS via cues.write_ass, loudness normalised to −14 LUFS. Every file is written under a temporary
  name and moved into place when complete (`_writing`), so a crash or two renders at once never leave
  a half-written shot or video under its real name.
"""
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..agents.vision import Frame
from ..contracts import (
    AssetRange, AudioItem, Line, Measured, Product, ProductBlocks, RenderResult, SourceVideo, TimeRange, Timeline,
    Transcript, Word,
)
from ..settings import ROOT
from .base import pause_after

PILOT = ROOT / "pilot" / "scripts"
if str(PILOT) not in sys.path:
    sys.path.insert(0, str(PILOT))

import common  # noqa: E402  (pilot/scripts)

W, H, FPS = 1080, 1920, 30


def path_of(asset_id: str) -> Path:
    p = ROOT / asset_id
    if not p.exists():
        raise FileNotFoundError(f"asset {asset_id!r} not found at {p}")
    return p


def _ms(seconds: float) -> int:
    return int(round(float(seconds) * 1000))


# ---- ASR ----------------------------------------------------------------------------------------

def _still_png(path: Path, piece) -> None:
    """A cut-out (bgr picture, 0..1 alpha) as a transparent PNG for the final pass."""
    import cv2
    import numpy as np

    pic, alpha = piece
    rgba = np.dstack([pic, np.clip(alpha * 255, 0, 255).astype(np.uint8)])
    path.write_bytes(cv2.imencode(".png", rgba)[1].tobytes())


class Listener:
    """The listening check's process (pilot/scripts/edge_check.py --serve), started when first needed and kept:
    loading its recognizer took as long as listening. It frees the GPU by itself when idle for a few minutes."""

    TIMEOUT_S = 900  # it may wait its turn for the GPU (common.gpu_slot) behind another video's listening

    def __init__(self):
        self._proc, self._lock = None, threading.Lock()

    def start(self):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = subprocess.Popen(
                    [sys.executable, str(PILOT / "edge_check.py"), "--serve", "--parent-pid", str(os.getpid())],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            return self._proc

    def check(self, jobs: list[dict]) -> list[dict]:
        """One caller at a time (PilotASR holds its lock). A process that ended in between is started again once."""
        for last in (False, True):
            proc = self.start()
            stuck = threading.Timer(self.TIMEOUT_S, proc.kill)
            stuck.start()
            try:
                proc.stdin.write(json.dumps({"jobs": jobs}).encode() + b"\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            except OSError:
                line = b""
            finally:
                stuck.cancel()
            if line:
                answer = json.loads(line)
                if "error" in answer:
                    raise RuntimeError(f"listening check: {answer['error']}")
                return answer["out"]
            proc.kill()
            if last:
                raise RuntimeError("the listening check ended without an answer")


@dataclass
class PilotASR:
    _edge_lock: object = field(default_factory=threading.Lock, repr=False)
    _quiet: dict = field(default_factory=dict, repr=False)  # (asset, start, end) → ms: storyboard and
    # match_assets ask for the same cut points, and a rework asks again

    _listener: object = field(default_factory=lambda: Listener(), repr=False)
    _files: dict = field(default_factory=dict, repr=False)  # video → lock: two runs of one replay at once
    _files_lock: object = field(default_factory=threading.Lock, repr=False)

    def warm(self) -> None:
        """Import the prototype's ASR module ahead of the first run (about 4 s of imports)."""
        import run_job  # noqa: F401

    def prepare_listening(self) -> None:
        """Load the listening check's recognizer (3-40 s, off a hard disk) while the script is being written."""
        self._listener.start()

    def _file(self, asset_id: str):
        """One run at a time transcribes a replay: its files are read, extended and written back."""
        with self._files_lock:
            return self._files.setdefault(asset_id, threading.Lock())

    def transcribe(self, asset_id: str, window: TimeRange | None = None) -> Transcript:
        import run_job

        with self._file(asset_id):
            rows = run_job.ensure_transcript(path_of(asset_id))
        lines = [Line(i=n, start_ms=_ms(r["start"]), end_ms=max(_ms(r["end"]), _ms(r["start"]) + 1), text=r["text"])
                 for n, r in enumerate(rows) if r["text"].strip()]
        if window:
            lines = [ln for ln in lines if ln.end_ms > window.start_ms and ln.start_ms < window.end_ms]
        return Transcript(asset_id=asset_id, range=window, model="faster-whisper large-v3", lines=lines)

    def clauses(self, asset_id: str, ranges: list[TimeRange]) -> Transcript:
        import run_job

        spans = run_job.merge_ranges([(r.start_ms / 1000, r.end_ms / 1000) for r in ranges], gap=0)
        with self._file(asset_id):
            clauses = run_job.ensure_words(path_of(asset_id), spans)
        inside = [c for c in clauses if any(a - 0.5 <= c["start"] and c["end"] <= b + 0.5 for a, b in spans)]
        lines = []
        for n, c in enumerate(inside):
            words = [Word(w=w["word"], start_ms=_ms(w["start"]), end_ms=_ms(w["end"])) for w in c["words"] or []]
            lines.append(Line(i=n, start_ms=_ms(c["start"]), end_ms=max(_ms(c["end"]), _ms(c["start"]) + 1),
                              text=c["text"], words=words or None))
        lines = self._with_missed(asset_id, ranges, lines)
        return Transcript(asset_id=asset_id, model="faster-whisper large-v3 (words)", lines=lines)

    def _with_missed(self, asset_id: str, ranges: list[TimeRange], lines: list[Line]) -> list[Line]:
        """The word pass plus the full transcript's lines where it heard nothing (music: it can lose 40 s of a
        selling stretch). Those lines have no word times; their captions are timed by their length."""
        try:
            full = [ln for ln in self.transcribe(asset_id).lines
                    if any(r.start_ms <= ln.start_ms and ln.end_ms <= r.end_ms for r in ranges)]
        except Exception:  # noqa: BLE001
            return lines
        heard = [(ln.start_ms, ln.end_ms) for ln in lines]
        missed = [ln for ln in full if not any(a < ln.end_ms and ln.start_ms < b for a, b in heard)]
        if sum(len(ln.text) for ln in missed) < 25:  # a short phrase here and there is not a hole
            return lines
        both = sorted([*lines, *missed], key=lambda ln: ln.start_ms)
        return [ln.model_copy(update={"i": n}) for n, ln in enumerate(both)]


    def quietest(self, asset_id: str, start_ms: int, end_ms: int) -> int:
        key = (asset_id, start_ms, end_ms)
        if key not in self._quiet:
            self._quiet[key] = self._measure_quietest(asset_id, start_ms, end_ms)
        return self._quiet[key]

    def speech_bounds(self, asset_id: str, first_start: int, last_end: int, prev_end: int | None,
                      next_start: int | None) -> tuple[int, int]:
        """Where a quote's sound really starts and ends, read from the audio (clipflow/audio_cut.py)."""
        import numpy as np

        from ..audio_cut import bounds, frames_db

        key = ("bounds", asset_id, first_start, last_end, prev_end, next_start)
        if key not in self._quiet:
            t0 = max(0, first_start - 800)
            raw = subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-ss", f"{t0 / 1000:.3f}",
                                  "-t", f"{(last_end + 1000 - t0) / 1000:.3f}", "-i", str(path_of(asset_id)),
                                  "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
            a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
            e = frames_db(a)
            self._quiet[key] = (bounds(e, t0, first_start, last_end, prev_end, next_start, voice=_voice(a))
                                if len(e) > 20 else None)
        if self._quiet[key] is None:
            raise ValueError("no audio")
        return self._quiet[key]

    def pauses(self, asset_id: str, start_ms: int, end_ms: int) -> tuple[int, int] | None:
        """(ms of pause before, ms of pause after) the stretch: the voice model's gaps nearest its two ends
        (clipflow/audio_cut.py); 0 where the anchor runs straight on."""
        import numpy as np

        from ..audio_cut import gaps

        out = []
        for edge, before in ((start_ms, True), (end_ms, False)):
            t0 = max(0, edge - 700)
            raw = subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-ss", f"{t0 / 1000:.3f}", "-t", "1.4",
                                  "-i", str(path_of(asset_id)), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                                 capture_output=True).stdout
            voice = _voice(np.frombuffer(raw, np.int16).astype(np.float32) / 32768)
            if voice is None:
                return None
            near = [g for g in gaps(voice, t0) if abs((g[1] if before else g[0]) - edge) <= 400]
            out.append(max((b - a for a, b in near), default=0))
        return out[0], out[1]

    def check_edges(self, jobs: list[dict]) -> list[dict]:
        """Each line listened to as it is cut (clipflow/edges.py): where it should start and end, and whether it
        says its words. The recognizer stays loaded between videos (Listener); asking again while it works waits."""
        with self._edge_lock:
            folder = ROOT / "pilot" / "work" / "edges"
            paths = [folder / (hashlib.sha256(json.dumps([EDGE_VERSION, j], sort_keys=True).encode()).hexdigest()[:20] + ".json")
                     for j in jobs]
            todo = [(j, p) for j, p in zip(jobs, paths, strict=True) if not p.exists()]
            if todo:
                folder.mkdir(parents=True, exist_ok=True)
                found = self._listener.check([{**j, "asset": str(path_of(j["asset"]))} for j, _ in todo])
                for (_, p), r in zip(todo, found, strict=True):
                    with _writing(p) as part:
                        part.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
            return [json.loads(p.read_text(encoding="utf-8")) for p in paths]

    def stops(self, asset_id: str, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Where she stops speaking, if only for a moment, in these stretches (clipflow/edges.py); kept on disk."""
        import numpy as np

        from .. import edges

        out, video = [], path_of(asset_id)
        for a, b in ranges:
            key = hashlib.sha256(json.dumps(["stops", EDGE_VERSION, asset_id, video.stat().st_size, a, b]).encode()).hexdigest()[:20]
            path = ROOT / "pilot" / "work" / "stops" / f"{key}.json"
            if not path.exists():
                raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{a / 1000:.3f}", "-t", f"{(b - a) / 1000:.3f}",
                                      "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     capture_output=True, stdin=subprocess.DEVNULL).stdout
                x = np.frombuffer(raw, np.float32)
                path.parent.mkdir(parents=True, exist_ok=True)
                with _writing(path) as part:
                    part.write_text(json.dumps(edges.stops(edges.loudness(x, 16000, _voice(x)), a)), encoding="utf-8")
            out += [tuple(v) for v in json.loads(path.read_text(encoding="utf-8"))]
        return sorted(out)

    def check_final(self, path: str, lines: list[tuple[int, int, str]]) -> list[dict]:
        """The finished video listened to, line by line (start, end, the words on screen): is each heard whole?"""
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        with self._edge_lock:
            return self._listener.check([{"asset": str(p), "start": a, "end": b, "line": text, "judge": True, "final": True}
                                         for a, b, text in lines])

    def inner_pauses(self, asset_id: str, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
        """[(start, end)] of the pauses in this stretch, from the voice model (clipflow/finish.py)."""
        import numpy as np

        from ..audio_cut import gaps

        key = ("inner", asset_id, start_ms, end_ms)
        if key not in self._quiet:
            t0 = max(0, start_ms - 320)
            raw = subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-ss", f"{t0 / 1000:.3f}",
                                  "-t", f"{(end_ms + 320 - t0) / 1000:.3f}", "-i", str(path_of(asset_id)), "-vn", "-ac",
                                  "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
            voice = _voice(np.frombuffer(raw, np.int16).astype(np.float32) / 32768)
            self._quiet[key] = [] if voice is None else gaps(voice, t0)
        return self._quiet[key]

    def loudness(self, asset_id: str, start_ms: int, end_ms: int) -> float | None:
        """RMS level of this stretch of audio in dBFS (the knowledge base: is the anchor audible?)."""
        import numpy as np

        raw = subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-ss", f"{start_ms / 1000:.3f}",
                              "-t", f"{max(0.05, (end_ms - start_ms) / 1000):.3f}", "-i", str(path_of(asset_id)),
                              "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
        if not len(a):
            return None
        rms = float(np.sqrt(np.mean(a * a)))
        return round(20 * np.log10(rms), 1) if rms > 0 else -120.0

    def _measure_quietest(self, asset_id: str, start_ms: int, end_ms: int) -> int:
        import numpy as np

        if end_ms - start_ms < 30:
            return start_ms
        raw = subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-ss", f"{start_ms / 1000:.3f}",
                              "-t", f"{(end_ms - start_ms) / 1000:.3f}", "-i", str(path_of(asset_id)), "-vn",
                              "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True).stdout
        a = np.frombuffer(raw, np.int16).astype(np.float32)
        w = 160  # 10 ms
        if len(a) < w:
            return start_ms
        energy = (a[:len(a) // w * w].reshape(-1, w) ** 2).mean(axis=1)
        return start_ms + int(np.argmin(energy)) * 10 + 5


EDGE_VERSION = 12  # of clipflow/edges.py and edge_check.py: a change there asks again (11: long lines heard whole;
# 12: 哇 a filler, a lost 然后/所以 at a line's start no fault)
_vad = None


def _voice(samples):
    """Speech probability per 32 ms (Silero VAD, bundled with faster-whisper, on the CPU); None if it
    can't run (then the cut is placed by loudness alone)."""
    global _vad
    import numpy as np

    try:
        if _vad is None:
            from faster_whisper.vad import get_vad_model

            _vad = get_vad_model()
        n = len(samples) // 512 * 512
        # a copy: the model writes into its input, and a buffer read straight from ffmpeg is read-only
        return _vad(np.array(samples[:n], dtype=np.float32)).reshape(-1) if n else None
    except Exception:  # noqa: BLE001
        return None


# ---- frames ---------------------------------------------------------------------------------------

@dataclass
class PilotFrames:
    cache: Path = ROOT / "pilot" / "work" / "presence"  # what was seen in the replay doesn't change
    _futures: dict = field(default_factory=dict, repr=False)
    _lock: object = field(default_factory=threading.Lock, repr=False)
    _ahead: object = field(default=None, repr=False)

    def _once(self, key: tuple, work):
        """`work()` once per key, ever: on disk, and asked for twice at a time it is worked out once."""
        from concurrent.futures import Future

        with self._lock:
            fut = self._futures.get(key)
            mine = fut is None
            if mine:
                fut = self._futures[key] = Future()
        if not mine:
            return fut.result()
        try:
            video = path_of(key[1])
            stamp = video.stat() if video.exists() else None
            name = json.dumps([PRESENCE_VERSION, *key, stamp and [stamp.st_size, int(stamp.st_mtime)]], ensure_ascii=False)
            path = self.cache / (hashlib.sha256(name.encode()).hexdigest()[:20] + ".json")
            if path.exists():
                value = json.loads(path.read_text(encoding="utf-8"))
            else:
                value = work(video)
                if stamp:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with _writing(path) as part:
                        part.write_text(json.dumps(value), encoding="utf-8")
            fut.set_result(value)
            return value
        except BaseException as e:
            with self._lock:
                self._futures.pop(key, None)  # asked again, tried again
            fut.set_exception(e)
            raise

    def outfit_spans(self, asset_id: str) -> list[tuple[int, int]]:
        """Where she wears the same outfit (clipflow/outfits.py), worked out once per file."""
        from ..outfits import outfit_spans

        return [tuple(x) for x in self._once(("outfits", asset_id), lambda video: outfit_spans(video, common.ffmpeg_bin()))]

    def look_ahead(self, asset_id: str, windows: list[tuple[int, int, int | None]]) -> None:
        """Work out `absent` for these in the background: matching the footage asks for dozens, one by one."""
        from concurrent.futures import ThreadPoolExecutor

        with self._lock:
            if self._ahead is None:
                self._ahead = ThreadPoolExecutor(max_workers=8, thread_name_prefix="presence")
        for w in windows:
            if ("seen", asset_id, *w[:2]) not in self._futures:
                self._ahead.submit(self._quietly, asset_id, *w)

    def _quietly(self, *args) -> None:
        with contextlib.suppress(Exception):
            self.absent(*args)

    def face(self, asset_id: str, at_ms: int) -> tuple[float, float, float, float] | None:
        """Where her face is around this moment, as shares of the frame; None when none is found twice."""
        at_ms = at_ms // 200 * 200
        try:
            box = self._once(("face", asset_id, at_ms), lambda video: _find_face(video, at_ms))
        except Exception:  # noqa: BLE001  (no OpenCV, unreadable frame: framed on the middle)
            return None
        return tuple(box) if box else None

    def full_length(self, asset_id: str, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
        """[(start_ms, end_ms)] where she is seen full length in this stretch of the replay: standing back from the
        camera, her face small, for at least two seconds running. The shop's editors open on such shots of the
        product worn; the frame tags (one every 2 s, and only near the lines) hardly ever catch them (2026-12-03:
        2-4 % of tags full length, while 8 runs of her full length in the coat were in 15 minutes of 人间晚秋)."""
        from concurrent.futures import ThreadPoolExecutor

        def one(chunk: int) -> list[int]:
            try:
                return self._once(("full", asset_id, chunk), lambda video: _full_length_seconds(video, chunk))
            except Exception:  # noqa: BLE001  not measured: none found
                return []

        chunks = list(range(start_ms // FULL_CHUNK_MS, (end_ms - 1) // FULL_CHUNK_MS + 1))
        with ThreadPoolExecutor(max_workers=max(1, min(4, len(chunks)))) as pool:
            seen = [t for got in pool.map(one, chunks) for t in got]
        runs: list[list[int]] = []
        for t in sorted(x for x in seen if start_ms <= x < end_ms):
            if runs and t - runs[-1][-1] <= 1000:
                runs[-1].append(t)
            else:
                runs.append([t])
        return [(r[0], r[-1] + 1000) for r in runs if len(r) >= FULL_LEAST_S]

    def clear(self, asset_id: str, at_ms: int) -> bool:
        """Is the picture clear from here on for the opening's first moment? Against how sharp this part of the replay
        usually is: a whirl of motion or the compression's blocks make a poor first impression (2026-12-01 review)."""
        try:
            chunk = at_ms // REF_CHUNK_MS
            usual = self._once(("usual", asset_id, chunk), lambda video: _usual_detail(video, chunk))
            got = self._once(("detail", asset_id, at_ms), lambda video: _detail(video, at_ms, OPENING_FRAMES))
        except Exception:  # noqa: BLE001  not measured: as it is
            return True
        return not got or sum(x < BLURRED * usual for x in got) < BLURRED_FRAMES

    def still(self, asset_id: str, at_ms: int) -> str:
        """One frame of it as a JPEG on disk (for asking a vision model about this moment)."""
        import vision

        video = path_of(asset_id)
        return str(vision.extract_frame(video, at_ms / 1000, ROOT / "pilot" / "work" / video.stem / "frames"
                                        / f"s{at_ms:09d}.jpg"))

    def sample(self, asset_id: str, ranges: list[TimeRange], every_ms: int) -> list[Frame]:
        import vision

        video = path_of(asset_id)
        folder = ROOT / "pilot" / "work" / video.stem / "frames"
        times = vision.grid_times([(r.start_ms / 1000, r.end_ms / 1000) for r in ranges], every_ms / 1000)
        frames = []
        for t in times:
            try:
                out = vision.extract_frame(video, t, folder / f"t{t:07.1f}.jpg")
            except Exception:  # noqa: BLE001  one unreadable frame is a gap in the grid, not a failed task
                continue
            frames.append(Frame(index=len(frames), asset_id=asset_id, at_ms=_ms(t), path=str(out)))
        return frames


    def standing(self, asset_id: str, start_ms: int, end_ms: int) -> bool | None:
        """Is her whole figure standing in the picture through this stretch, by the person segmenter (STANDING_FPS a
        second)? None when it can't be told (no segmenter). The face and body detectors behind `absent` lose her at
        full length (寒屿清川, 2026-12-09: found in half the frames, so all 26 head-to-foot moments the look step had
        tagged counted as her out of the picture, and the opening fell back to her half-length, hands busy)."""
        from .segment import available

        if not available():
            return None
        try:
            seen = self._once(("standing3", asset_id, start_ms, end_ms),
                              lambda video: _standing_frames(video, start_ms, end_ms))
        except Exception:  # noqa: BLE001  not measured
            return None
        # in view throughout, head to foot where it starts: walking at the camera she fills the frame by the end
        # (人间晚秋's approved opening, 2026-12-09), which is the editors' shot, not her out of it
        return (bool(seen) and sum(p for p, _ in seen) >= STANDING_SHARE * len(seen)
                and any(w for _, w in seen[:STANDING_START]))

    def standing_full(self, asset_id: str, start_ms: int, end_ms: int) -> bool:
        """For a planned studio opening, require visible feet throughout instead of at one point."""
        from .segment import available

        if not available():
            return False
        try:
            seen = self._once(("standing-full", asset_id, start_ms, end_ms),
                              lambda video: _standing_frames(video, start_ms, end_ms, feet_inside=True))
        except Exception:  # noqa: BLE001  unverified opening
            return False
        return (len(seen) >= 2 and all(whole for _, whole in seen[:2])
                and all(present for present, _ in seen) and sum(whole for _, whole in seen) * 2 >= len(seen))

    def absent(self, asset_id: str, start_ms: int, end_ms: int, min_ms: int | None = None) -> list[tuple[int, int]]:
        """Cache the presence check per source window, including when matching footage again."""
        seen = self._once(("seen", asset_id, start_ms, end_ms), lambda video: in_picture(video, start_ms, end_ms))
        return spans_without(seen, start_ms, min_ms or ABSENT_MS)


# Someone counts as in the picture when OpenCV finds a face (front or side), or failing that a person
# (HOG): an anchor leaning in to show the fabric or turning round loses her face for a frame or two,
# not more. Measured 2026-11-28 on three videos: good live shots never missed more than 1 frame in a
# row at 4 per second; the anchor bending out of frame missed 8 (2 s).
PRESENCE_VERSION = 1  # a change to the checks below looks again
PRESENCE_FPS = 4
ABSENT_MS = 1250  # shorter gaps are a turn or a lean
_local = threading.local()  # OpenCV's detectors are not safe to share between threads:
# shared, the parallel checks of one plan failed at random and a bend-out was kept (2026-11-28)


FULL_CHUNK_MS = 300_000  # the replay is looked at for full-length moments in stretches this long, once each
FULL_FACE = 0.15  # her face narrower than this share of the frame: she stands back, seen head to foot (up close: 0.3)
FULL_LEAST_S = 2  # seconds running


def _full_length_seconds(video: Path, chunk: int) -> list[int]:
    """The seconds (ms) of this stretch where a face is found and is small: one frame a second."""
    import cv2
    import numpy as np

    w, h = 360, 640
    start = chunk * FULL_CHUNK_MS
    raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{start / 1000:.3f}", "-t", f"{FULL_CHUNK_MS / 1000:.3f}",
                          "-i", str(video), "-vf", f"fps=1,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    front, side, _ = _presence_detectors()
    out = []
    for k, g in enumerate(np.frombuffer(raw, np.uint8)[:len(raw) // (w * h) * w * h].reshape(-1, h, w)):
        faces = [b for d in (front, side) for b in d.detectMultiScale(g, 1.1, 5, minSize=(16, 16)) if b[1] < h * 0.5]
        if faces and 0 < max(b[2] for b in faces) / w < FULL_FACE:
            out.append(start + k * 1000)
    return out


STANDING_FPS = 2
STANDING_SHARE = 0.75  # of the frames looked at must show her: a turn may lose her for one
STANDING_START = 2  # one of the first frames (0.5 s) must show her whole figure inside the frame: the first impression
IN_VIEW = 0.02  # of the frame her figure covers at least: in view
SIDE_MARGIN = 0.02  # of the width: a figure touching the side is her walking in or out (一帘竹吟, 2026-12-09)


def _standing_frames(video: Path, start_ms: int, end_ms: int, *, feet_inside=False) -> list[tuple[bool, bool]]:
    """(in view, her whole figure inside the frame) for each frame looked at."""
    import numpy as np

    from .cutout import _read, whole_figure
    from .segment import person

    frames = _read(common.ffmpeg_bin(), video, start_ms, max(0.5, (end_ms - start_ms) / 1000), STANDING_FPS)
    out = []
    for im in frames:
        soft = person(im)
        ys, xs = np.where(soft > 0.5)
        h, w = soft.shape
        inside = bool(len(xs)) and bool(xs.min() > SIDE_MARGIN * w and xs.max() < (1 - SIDE_MARGIN) * w)
        if feet_inside:
            inside = inside and bool(ys.max() < 0.976 * h)
        out.append((bool((soft > 0.5).mean() >= IN_VIEW), bool(whole_figure(soft)) and inside))  # plain bools: cached as JSON
    return out


def _presence_detectors():
    if getattr(_local, "detectors", None) is None:
        import cv2

        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        _local.detectors = (cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
                            cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml"), hog)
    return _local.detectors


OPENING_FRAMES = 8  # looked at from the start of an opening, 6 a second
BLURRED = 0.5  # of the usual detail: below this a frame is blurred (real openings: 0.2-0.45 bad, 0.65-1.3 good)
BLURRED_FRAMES = 2  # this many blurred ones make it a poor opening
REF_CHUNK_MS = 300_000


def _detail(video: Path, at_ms: int, n: int) -> list[float]:
    """How much fine detail each of `n` frames has, 6 a second: the upper quartile over tiles, background aside."""
    import cv2
    import numpy as np

    w, h = 540, 960
    raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{max(0, at_ms) / 1000:.3f}", "-t", f"{n / 6 + 0.1:.2f}",
                          "-i", str(video), "-vf", f"fps=6,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL).stdout
    out = []
    for g in np.frombuffer(raw, np.uint8)[:len(raw) // (w * h) * w * h].reshape(-1, h, w)[:n]:
        x = cv2.Laplacian(g[int(.12 * h):int(.8 * h), int(.1 * w):int(.9 * w)].astype(np.float32), cv2.CV_32F)
        tiles = [x[i:i + 40, j:j + 40].var() for i in range(0, x.shape[0] - 39, 40) for j in range(0, x.shape[1] - 39, 40)]
        out.append(float(np.percentile(tiles, 75)))
    return out


def _usual_detail(video: Path, chunk: int) -> float:
    import numpy as np

    seen = [x for k in range(8) for x in _detail(video, int((chunk + (k + 0.5) / 8) * REF_CHUNK_MS), 2)]
    return float(np.median(seen)) if seen else 0.0


def _find_face(video: Path, at_ms: int):
    import cv2
    import numpy as np

    w, h = 540, 960
    raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{max(0, at_ms - 400) / 1000:.3f}", "-t", "0.9",
                          "-i", str(video), "-vf", f"fps=4,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    front, side, _ = _presence_detectors()
    found = []
    for g in np.frombuffer(raw, np.uint8)[:len(raw) // (w * h) * w * h].reshape(-1, h, w):
        boxes = [b for d in (front, side) for b in d.detectMultiScale(g, 1.1, 5, minSize=(34, 34)) if b[1] < h * 0.6]
        if boxes:
            found.append(max(boxes, key=lambda b: b[2]))
    if len(found) < 2:
        return None
    x, y, fw, fh = np.median(np.array(found), axis=0)
    if max(abs(b[0] - x) for b in found) > 0.12 * w:  # not the same thing twice
        return None
    return float(x / w), float(y / h), float(fw / w), float(fh / h)


def absent_spans(video: Path, start_ms: int, end_ms: int, min_ms: int = ABSENT_MS) -> list[tuple[int, int]]:
    """[(start_ms, end_ms)] where nobody is in view for at least `min_ms`. Without OpenCV: [] (not checked)."""
    return spans_without(in_picture(video, start_ms, end_ms), start_ms, min_ms)


def in_picture(video: Path, start_ms: int, end_ms: int) -> list[bool]:
    """Is somebody in view, PRESENCE_FPS times a second."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    w, h = 270, 480
    raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{start_ms / 1000:.3f}",
                          "-t", f"{(end_ms - start_ms) / 1000:.3f}", "-i", str(video),
                          "-vf", f"fps={PRESENCE_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    front, side, hog = _presence_detectors()
    seen = []
    for frame in np.frombuffer(raw, np.uint8)[: len(raw) // (w * h) * w * h].reshape(-1, h, w):
        g = cv2.equalizeHist(frame)
        face = (len(front.detectMultiScale(g, 1.1, 4, minSize=(24, 24)))
                or len(side.detectMultiScale(g, 1.1, 4, minSize=(24, 24)))
                or len(side.detectMultiScale(cv2.flip(g, 1), 1.1, 4, minSize=(24, 24))))
        seen.append(bool(face) or len(hog.detectMultiScale(frame, winStride=(8, 8), scale=1.05)[0]) > 0)
    return seen


def spans_without(seen: list[bool], start_ms: int, min_ms: int) -> list[tuple[int, int]]:
    step = 1000 // PRESENCE_FPS
    spans, run = [], None
    for n, present in enumerate([*seen, True]):
        if not present and run is None:
            run = n
        elif present and run is not None:
            if (n - run) * step >= min_ms:
                spans.append((start_ms + run * step, start_ms + n * step))
            run = None
    return spans


# ---- catalog and library ------------------------------------------------------------------------

def _product_yaml(name: str) -> dict:
    path = ROOT / "products" / f"{name}.yaml"
    if not path.exists():
        raise KeyError(name)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass
class YamlCatalog:
    """products/<款名>.yaml → Product."""

    def get(self, product_id: str) -> Product:
        p = _product_yaml(product_id)
        return Product(**{k: p.get(k) for k in Product.model_fields if p.get(k) is not None})

    def ids(self) -> list[str]:
        return sorted(p.stem for p in (ROOT / "products").glob("*.yaml"))

    def presenter_footage(self, product_id: str) -> list[str]:
        """Catalog-confirmed presenter takes without carrying local paths into model prompts."""
        try:
            return _product_yaml(product_id).get("presenter_footage") or []
        except KeyError:
            return []

    def model_footage(self, product_id: str) -> dict[str, list[str]]:
        """Verified try-on clips by variant, kept separate from the livestream presenter."""
        try:
            return _product_yaml(product_id).get("model_footage") or {}
        except KeyError:
            return {}


# prototype shot tags → contract shot types
SHOT_MAP = {"full_body": "look_full", "lower_body": "detail_fit", "upper_body": "look_half",
            "face_closeup": "talking_head", "hem_shoes": "detail_fit", "fabric_detail": "detail_fabric",
            "hanging": "hanging", "flat_lay": "flat_lay", "other": "other"}


def _same_color(a: str, b: str) -> bool:
    """The same colour under two names: equal once 色 and 炭/碳 are set aside, or one name is a more
    specific version of the other (浅灰绿 is a 绿, 炭灰 a 灰). Exact names only made every clip of a
    product unfindable when its sheet's colour was reworded (浅灰绿色 → 绿色, 2026-11-28). 浅蓝 and 深蓝
    stay apart: neither name contains the other."""
    def norm(s):
        return (s or "").replace("炭", "碳").replace("色", "").strip()

    x, y = norm(a), norm(b)
    if not x or not y:
        return False
    return x == y or (x.endswith(y) if len(x) > len(y) else y.endswith(x))


@dataclass
class PilotLibrary:
    """Product footage from products/<款名>.yaml, tagged by the prototype (stand-in for ingestion)."""

    _shots: dict = field(default_factory=dict)

    def replays_for(self, product: str) -> list[SourceVideo]:
        return [SourceVideo(asset_id=r["file"]) for r in _product_yaml(product).get("replays", [])]

    def linked_blocks(self, product: str, asset_id: str) -> ProductBlocks | None:
        return None  # ingestion doesn't attribute replays yet: locate_product does it

    def shots(self, product: str) -> list[dict]:
        if product not in self._shots:
            import vision

            out = []
            for folder in _product_yaml(product).get("product_shots", []):
                color = Path(folder.rstrip("/")).name
                cache = ROOT / "pilot" / "work" / "_shots" / color / "vision.json"
                tags = json.loads(cache.read_text(encoding="utf-8"))["shots"] if cache.exists() else {}
                for s in vision.list_shots(folder):
                    key = vision.shot_key(Path(s["file"]))
                    frames = tags.get(key, [])
                    usable = [f for f in frames if f.get("pants") != "none" and f.get("same") != "no"]
                    if not usable:
                        continue
                    shot = max(set(f["shot"] for f in usable), key=[f["shot"] for f in usable].count)
                    out.append({"asset_id": str(Path(s["file"]).relative_to(ROOT)).replace("\\", "/"),
                                "duration_ms": _ms(s["duration"]), "shot_type": SHOT_MAP.get(shot, "other"),
                                "color": color, "clear": sum(f.get("pants") == "clear" for f in usable)})
            self._shots[product] = sorted(out, key=lambda s: -s["clear"])
        return self._shots[product]

    def find(self, product, colors, shot_type, min_ms):
        out = []
        for s in self.shots(product):
            if shot_type and s["shot_type"] != shot_type:
                continue
            if colors and not any(_same_color(s["color"], c) for c in colors):
                continue
            if s["duration_ms"] < min(min_ms, 2000):
                continue
            color = next((c for c in colors if _same_color(s["color"], c)), s["color"])
            start = min(1000, max(0, s["duration_ms"] - min_ms))  # skip the first second (camera settling)
            out.append((s["asset_id"], AssetRange(start_ms=start, end_ms=s["duration_ms"], shot_type=s["shot_type"],
                                                  color=color, confirmed=False)))
        return out

    def reference_images(self, product: str) -> list[str]:
        refs = []
        for folder in _product_yaml(product).get("product_shots", []):
            refs += sorted(str(p) for p in (ROOT / "pilot" / "work" / "_shots" / Path(folder.rstrip("/")).name
                                            / "frames").glob("ref_*.jpg"))
        return refs[:2]


class NoCases:
    """No case library: without the database, or before the reference libraries are imported."""

    def similar(self, category, price, focus=(), hook_style="any", k=3):
        return []

    def hooks(self, category, query, hook_style="any", k=5):
        return []


# ---- rendering ------------------------------------------------------------------------------------

FONTS = ROOT / "assets" / "fonts"  # fonts that don't ship with Windows (the host tag's), used by name in the .ass


def _subtitles(folder: Path) -> str:
    """The subtitle filter, with the project's own fonts beside it when there are any (copied in: the render folder is
    a temporary one, on another drive than the project)."""
    found = [f for f in FONTS.glob("*") if f.suffix.lower() in (".ttf", ".otf", ".ttc")] if FONTS.is_dir() else []
    if not found:
        return "subtitles=captions.ass"
    import shutil

    (folder / "fonts").mkdir(exist_ok=True)
    for f in found:
        shutil.copy2(f, folder / "fonts" / f.name)
    return "subtitles=captions.ass:fontsdir=fonts"


def _run(cmd: list, cwd=None) -> None:
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {r.stderr[-800:]}")


LEFTOVER_S = 24 * 3600  # temporary files from a killed render are swept after a day


@contextmanager
def _writing(out: Path):
    """Write `out` crash-safely: yield a temporary path next to it; when the block succeeds, move the
    finished file into place in one step. Under the real name there is only ever a complete file, so
    a crash or kill mid-write can't leave a half-written shot that the cache would reuse, and a second
    renderer (an old worker that lost its lease) can't interleave its bytes with ours."""
    tmp = out.with_name(f".{out.stem}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part{out.suffix}")
    try:
        yield tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _publish(tmp, out)


def _publish(tmp: Path, out: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(tmp, out)
            return
        except PermissionError:  # Windows: the target is open (being concatenated, measured or downloaded)
            if out.exists():
                # Another renderer finished the same file first. Same cache key / same timeline version
                # means the same content, so theirs is as good as ours.
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.2 * (attempt + 1))
    os.replace(tmp, out)


def _sweep(folder: Path) -> None:
    """Remove temporary files left by renders that were killed (they are never read)."""
    cutoff = time.time() - LEFTOVER_S
    for p in folder.glob(".*.part.*"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass


def _playable(path: Path) -> bool:
    """A cached shot is reused only if ffprobe reads it as a video with a duration. Files written by
    older code (before `_writing`) may be truncated."""
    try:
        info = common.probe(path)
        return float(info["format"].get("duration", 0)) > 0 and any(
            s.get("codec_type") == "video" for s in info["streams"])
    except Exception:  # noqa: BLE001
        return False


def _finite(value) -> bool:
    try:
        return abs(float(value)) != float("inf")
    except (TypeError, ValueError):
        return False


def _loudness(path: Path, af: str) -> dict | None:
    """Run ffmpeg's loudnorm in measuring mode over `path`; return its JSON stats (input_i, …)."""
    r = subprocess.run([common.ffmpeg_bin(), "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", af,
                        "-f", "null", "-"],  # audio only: decoding the video too took twice as long
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    return json.loads(m.group(0)) if m else None


LEVEL_TRIES = 3  # measure-and-correct passes
LEVEL_CLOSE = 0.4  # LU from the target that is close enough


def _settle_level(path: Path, target: float) -> None:
    """Bring `path` (in place) to `target` LUFS with plain gain under a peak limiter, measured after the limiter each
    time. One unmeasured pass of at most 3 dB left a peaky voice at -14.4 LUFS, under the -12 ±1 the check asks
    (风声若梦, 2026-12-03): the limiter took back part of the gain."""
    tmp = path.with_name(path.stem + "_lv.wav")
    for _ in range(LEVEL_TRIES):
        m = _loudness(path, "loudnorm=I=-12:TP=-1.5:LRA=7:print_format=json")
        if not m or not _finite(m.get("input_i")):
            return
        gain = target - float(m["input_i"])
        tp = float(m["input_tp"]) if _finite(m.get("input_tp")) else -2.0
        if abs(gain) <= LEVEL_CLOSE and tp <= -1.5:
            return
        _run([common.ffmpeg_bin(), "-loglevel", "error", "-y", "-i", path, "-af",
              f"volume={max(-6.0, min(6.0, gain)):.2f}dB,alimiter=limit=0.82:level=false", "-c:a", "pcm_s16le", tmp])
        tmp.replace(path)


def _gate_voice(src: Path, dst: Path) -> bool:
    """Write `src`'s sound to `dst` (48 kHz stereo WAV) silent in every pause of the voice
    (clipflow/audio_cut.py gate). False, and nothing written, if the voice model can't run."""
    import numpy as np

    from ..audio_cut import gate

    def pcm(rate: int, ch: int) -> np.ndarray:
        raw = subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-i", str(src), "-vn", "-ac", str(ch),
                              "-ar", str(rate), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32)

    voice = _voice(pcm(16000, 1))
    if voice is None:
        return False
    stereo = pcm(48000, 2).reshape(-1, 2)
    out = stereo * gate(voice, len(stereo), 48000)[:, None]
    subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "2",
                    "-i", "-", "-c:a", "pcm_s16le", str(dst)], input=out.astype(np.float32).tobytes(), check=True)
    return True


def _wrap(text: str, width: int = 14) -> str:
    """Two caption lines at most, split near the middle (ASS line break: \\N)."""
    text = text.strip("，,。 ")
    if len(text) <= width:
        return text
    cut = len(text) // 2
    for d in range(0, cut):
        for k in (cut - d, cut + d):
            if 0 < k < len(text) and text[k - 1] in "，,。！？ ":
                return text[:k].strip("，, ") + "\\N" + text[k:].strip("，, ")
    return text[:cut] + "\\N" + text[cut:]


_parts = None
_parts_lock = threading.Lock()


def _parts_pool(n: int):
    global _parts
    from concurrent.futures import ThreadPoolExecutor

    with _parts_lock:
        if _parts is None:
            _parts = ThreadPoolExecutor(max_workers=n, thread_name_prefix="render")
        return _parts


@dataclass
class PilotRenderer:
    out_root: Path = ROOT / "renders"
    cache: Path = ROOT / "pilot" / "work" / "parts"
    parallel_parts: int = 8  # shots encoded at once

    def _part(self, item, audio, enc) -> tuple[Path, bool]:
        """One shot as a 1080x1920/30fps clip with its audio. Cached by content → partial re-render."""
        key = hashlib.sha256(json.dumps([item.model_dump(exclude={"at_ms", "lift_shadows"}),
                                         audio.model_dump(exclude={"at_ms"}) if audio else None],
                                        sort_keys=True).encode()).hexdigest()[:16]
        # .mov with PCM audio: exact to the sample. AAC parts each carried ~35 ms of encoder padding,
        # and joining them without re-encoding added it up: on a 6-shot video the voice ended 0.2 s
        # behind the picture (2026-11-28). The final pass encodes AAC once, for the whole video.
        out = self.cache / f"{key}.mov"
        if out.exists():
            if _playable(out):
                return out, True
            out.unlink(missing_ok=True)  # damaged: render it again
        out.parent.mkdir(parents=True, exist_ok=True)
        # a whole number of frames, and the sound cut to exactly that length: a shot's picture is
        # otherwise rounded up to the next frame, and over many shots it ran ahead of the sound
        frames = max(1, round((item.out_ms - item.in_ms) * FPS / 1000))
        dur = frames / FPS
        cmd = [common.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y"]
        if item.asset_id == "placeholder:missing":
            cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", f"color=c=gray:s={W}x{H}:r={FPS}"]
        else:
            cmd += ["-ss", f"{item.in_ms / 1000:.3f}", "-t", f"{dur:.3f}", "-i", str(path_of(item.asset_id))]
        if audio:
            cmd += ["-ss", f"{audio.in_ms / 1000:.3f}", "-t", f"{dur:.3f}", "-i", str(path_of(audio.asset_id))]
        else:
            cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},"
              f"format=yuv420p,setsar=1,tpad=stop_mode=clone:stop_duration={dur:.3f}[v]")  # hold the last frame
              # if the footage is shorter than the shot (a voice line longer than the clip)
        # short fade in, longer fade out: the last syllable decays instead of stopping dead
        # short fades: the cuts are on the voice's real onset and decay now (clipflow/audio_cut.py); a
        # 150 ms fade-out over a syllable still sounding was heard as the last sound being cut off
        fades = (["afade=t=in:d=0.03"] if not audio or audio.fade_in else []) + (
            [f"afade=t=out:st={max(0.0, dur - 0.08):.3f}:d=0.08"] if not audio or audio.fade_out else [])
        af = "[1:a]" + "".join(f"{f}," for f in fades) + "aresample=48000,apad[a]"
        with _writing(out) as tmp:
            _run(cmd + ["-filter_complex", f"{vf};{af}", "-map", "[v]", "-map", "[a]",
                        "-frames:v", str(frames), "-t", f"{dur:.6f}", *enc,
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(tmp)])
        return out, False

    def _cutouts(self, timeline: Timeline) -> list:
        """[(cutout, its frames)]; one that can't be cut cleanly is left out."""
        from .cutout import NoCutout, sequence

        out = []
        for c in timeline.cutouts:
            try:
                out.append((c, sequence(c, path_of(c.asset_id), common.ffmpeg_bin())))
            except NoCutout as e:
                print(f"cutout left out: {e}", flush=True)
        return out

    def _finished_part(self, item, frames: int, enc, cutouts=()) -> tuple[Path, bool]:
        """One picture with the house finish, without sound. Cached by content like `_part`."""
        from .cutout import CUTOUT_VERSION, DETAIL_FRAME_VERSION, placed
        from .finish_render import finished_frames

        end = item.at_ms + frames * 1000 / FPS
        cutouts = [(c, seq) for c, seq in cutouts if c.at_ms < end and item.at_ms < c.end_ms]
        over = [[f"cut-{CUTOUT_VERSION}", item.at_ms, c.model_dump()] for c, _ in cutouts]
        if item.frame or item.focus_windows:
            over.append([f"detail-frame-{DETAIL_FRAME_VERSION}"])
        attrs = item.model_dump(exclude={"at_ms", "shot_seq", "out_ms"})
        if not item.frame:
            del attrs["frame_style"]
        if not item.focus_windows:
            del attrs["focus_windows"]
        if not attrs["lift_shadows"]:
            del attrs["lift_shadows"]  # unchanged pictures keep their existing cache keys
        key = hashlib.sha256(json.dumps(["finish-2", frames, attrs, *over],
                                         sort_keys=True).encode()).hexdigest()[:16]
        out = self.cache / f"f{key}.mp4"
        if out.exists():
            if _playable(out):
                return out, True
            out.unlink(missing_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        with _writing(out) as tmp:
            if item.asset_id == "placeholder:missing":
                _run([common.ffmpeg_bin(), "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                      f"color=c=gray:s={W}x{H}:r={FPS}", "-frames:v", str(frames), *enc, "-pix_fmt", "yuv420p", tmp])
            else:
                p = subprocess.Popen([common.ffmpeg_bin(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
                                      "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
                                      "scale=out_color_matrix=bt709:out_range=tv", *enc, "-pix_fmt", "yuv420p",
                                      "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                      str(tmp)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    for k, im in enumerate(finished_frames(item, path_of(item.asset_id), common.ffmpeg_bin(),
                                                           common.ffmpeg_bin("ffprobe"), frames, W, H, FPS)):
                        for c, seq in cutouts:
                            im = placed(im, seq, item.at_ms + k * 1000 / FPS, c.at_ms, c.end_ms)
                        p.stdin.write(memoryview(im).cast("B"))
                    p.stdin.close()
                    err = p.stderr.read().decode("utf-8", "replace")
                    if p.wait():
                        raise RuntimeError(f"ffmpeg failed ({p.returncode}): {err[-800:]}")
                finally:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
        return out, False

    def _render_finished(self, timeline: Timeline) -> RenderResult:
        """The house style (clipflow/finish.py): pictures frame by frame, one clean voice track, text."""
        from concurrent.futures import ThreadPoolExecutor

        import numpy as np

        from .finish_render import SR, ass, at_tempo, daisy_png, mascot_overlay, voice_track

        if self.cache.exists():
            _sweep(self.cache)
        # frames by where a picture starts and ends on the timeline, so rounding never adds up
        ends = [*[v.at_ms for v in timeline.video[1:]], max(v.at_ms + v.out_ms - v.in_ms for v in timeline.video)]
        counts = [max(1, round(e * FPS / 1000) - round(v.at_ms * FPS / 1000))
                  for v, e in zip(timeline.video, ends, strict=True)]
        enc = common.video_encoder_args()
        # the longest first: the last picture to finish is a short one. One pool for every video being
        # rendered: the encoder takes a limited number of sessions, and more at once isn't faster
        work = list(zip(timeline.video, counts, strict=True))
        cost = [n * (2.5 if v.smooth == "interpolate" else 1.5 if not v.live else 1) for v, n in work]
        cutouts = self._cutouts(timeline)
        # a still (the outfit sticker) goes on in the final pass, once, as one picture: pasted frame by frame into
        # every part it took render from ~20 s to ~130 s and kept no part reusable (2026-12-07)
        stills = [(c, seq) for c, seq in cutouts if getattr(c, "still", False)]
        cutouts = [(c, seq) for c, seq in cutouts if not getattr(c, "still", False)]
        with ThreadPoolExecutor(max_workers=1) as pool:
            s = timeline.tempo  # put together at her own pace, then sped up as a whole
            sound = pool.submit(voice_track, [a.model_copy(update={"at_ms": round(a.at_ms * s)}) for a in timeline.audio],
                                round(timeline.duration_ms * s), common.ffmpeg_bin(), path_of, _voice)
            parts = {k: _parts_pool(self.parallel_parts).submit(self._finished_part, *work[k], enc, cutouts)
                     for k in sorted(range(len(work)), key=lambda k: -cost[k])}
            done = [parts[k].result() for k in range(len(work))]
            voice = at_tempo(sound.result(), s, common.ffmpeg_bin(), timeline.duration_ms)
        out_dir = self.out_root / timeline.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        final = out_dir / f"final_v{timeline.version}.mp4"
        total, fade = timeline.duration_ms / 1000, timeline.fade_out_ms / 1000
        hold = max(0.0, total - sum(counts) / FPS)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "list.txt").write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p, _ in done),
                                             encoding="utf-8")
            (folder / "captions.ass").write_text(ass(timeline), encoding="utf-8")
            subprocess.run([common.ffmpeg_bin(), "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                            "-i", "-", "-af", "acompressor=threshold=-20dB:ratio=2.5:attack=6:release=120:makeup=1.5",
                            "-c:a", "pcm_s16le", str(folder / "voice.wav")],
                           input=voice.astype(np.float32).tobytes(), check=True)
            af = f"loudnorm=I={timeline.canvas.lufs:g}:TP=-1.5:LRA=7"
            m = _loudness(folder / "voice.wav", f"{af}:print_format=json")
            if m and all(_finite(m.get(k)) for k in ("input_i", "input_tp", "input_lra", "input_thresh")):
                af += (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
                       f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}")
            # loudnorm lands up to 1 LU low where it limits peaks: the rest by plain gain, peaks held
            _run([common.ffmpeg_bin(), "-loglevel", "error", "-y", "-i", folder / "voice.wav", "-af", af, "-ar", "48000",
                  "-c:a", "pcm_s16le", folder / "level.wav"])
            _settle_level(folder / "level.wav", timeline.canvas.lufs)
            from .music import pick, tracks, with_bed

            track = pick(timeline.run_id, tracks())  # the shop's licensed music, when there is any (workers/music.py)
            if track is not None:
                with_bed(common.ffmpeg_bin(), folder / "level.wav", track, total, timeline.canvas.lufs, folder / "mix.wav")
                (folder / "mix.wav").replace(folder / "level.wav")
                _settle_level(folder / "level.wav", timeline.canvas.lufs)
            af = "anull"
            vf = f"tpad=stop_mode=clone:stop_duration={hold:.3f},{_subtitles(folder)}"
            if fade:
                vf += f",fade=t=out:st={total - fade:.3f}:d={fade:.3f}"
                af += f",afade=t=out:st={total - fade:.3f}:d={fade:.3f}"
            _sweep(out_dir)
            inputs, picture = [], ["-map", "0:v", "-vf", vf + ",format=yuv420p"]
            moving = mascot_overlay(timeline, total)
            if moving or stills:  # the daisy walking along the bottom, the sticker; faded out with the rest at the end
                before, _, after = vf.partition(",fade=")
                graph, cur, n = f"[0:v]{before}[b]", "b", 2
                if moving:
                    daisy_png(folder / "daisy.png", next(o.size for o in timeline.overlays if o.kind == "progress") * 2)
                    inputs += ["-loop", "1", "-i", "daisy.png"]
                    graph += f";[{cur}][{n}:v]{moving}:shortest=1[d]"
                    cur, n = "d", n + 1
                for k, (c, (pieces, (x, y))) in enumerate(stills):
                    _still_png(folder / f"still{k}.png", pieces[0])
                    a, b = c.at_ms / 1000, c.end_ms / 1000
                    inputs += ["-loop", "1", "-i", f"still{k}.png"]
                    graph += (f";[{n}:v]format=rgba,fade=t=in:st={a:.3f}:d=0.25:alpha=1,"
                              f"fade=t=out:st={max(a, b - 0.15):.3f}:d=0.15:alpha=1[s{k}]"
                              f";[{cur}][s{k}]overlay=x={x}:y={y}:enable='between(t,{a:.3f},{b:.3f})':shortest=1[o{k}]")
                    cur, n = f"o{k}", n + 1
                graph += f";[{cur}]{'fade=' + after + ',' if after else ''}format=yuv420p[v]"
                picture = ["-filter_complex", graph, "-map", "[v]"]
            with _writing(final) as part:
                _run([common.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                      "-i", "list.txt", "-i", "level.wav", *inputs, *picture, "-map", "1:a",
                      "-r", str(FPS), *enc, "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                      "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}",
                      "-movflags", "+faststart", str(part.resolve())], cwd=tmp)
        path = final.relative_to(ROOT) if final.is_relative_to(ROOT) else final
        return RenderResult(run_id=timeline.run_id, timeline_version=timeline.version,
                            path=str(path).replace("\\", "/"),
                            reused_shots=[v.shot_seq for v, (_, hit) in zip(timeline.video, done, strict=True) if hit])

    def has(self, path: str) -> bool:
        """Is this file of a run there (the cover beside its video)?"""
        p = Path(path)
        return (p if p.is_absolute() else ROOT / p).is_file()

    def cover(self, timeline: Timeline, title: str) -> str | None:
        """cover_v<n>.jpg next to the video (workers/cover.py): her opening shot, framed, the product's name on it."""
        from .cover import figure_cover, make_cover

        out = self.out_root / timeline.run_id / f"cover_v{timeline.version}.jpg"
        sticker = next((c for c in timeline.cutouts if c.still), None)  # her whole figure, found for the sticker
        if sticker and figure_cover(common.ffmpeg_bin(), path_of(sticker.asset_id), sticker, title, out):
            return str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out).replace("\\", "/")
        first = next((v for v in timeline.video if v.live), timeline.video[0])
        if first.asset_id == "placeholder:missing":
            return None
        at = first.in_ms  # the opening picture starts on a frame checked to be sharp (video.opening_shows_it)
        make_cover(common.ffmpeg_bin(), path_of(first.asset_id), at, title, out)
        return str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out).replace("\\", "/")

    def render(self, timeline: Timeline, previous: RenderResult | None = None) -> RenderResult:
        import cues as cuelib

        if timeline.finished:
            return self._render_finished(timeline)

        enc = common.video_encoder_args()
        if self.cache.exists():
            _sweep(self.cache)
        audio_at = {a.at_ms: a for a in timeline.audio}
        # the shots are independent: encode them side by side (NVENC takes several sessions at once)
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=self.parallel_parts) as pool:
            done = list(pool.map(lambda item: self._part(item, audio_at.get(item.at_ms), enc), timeline.video))
        parts = [part for part, _ in done]
        reused = [item.shot_seq for item, (_, hit) in zip(timeline.video, done, strict=True) if hit]
        out_dir = self.out_root / timeline.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        final = out_dir / f"final_v{timeline.version}.mp4"
        with tempfile.TemporaryDirectory() as tmp:
            listing = Path(tmp) / "list.txt"
            listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
            cut = Path(tmp) / "cut.mov"
            _run([common.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                  "-i", listing, "-c", "copy", cut])
            cue_list = [{"start": c.start_ms / 1000, "end": c.end_ms / 1000, "text": _wrap(c.text),
                         "pos": c.position} for c in timeline.captions]
            card = timeline.end_card
            card_cue = {"start": card.start_ms / 1000, "end": card.end_ms / 1000, "lines": card.lines} if card else None
            cuelib.write_ass(Path(tmp) / "captions.ass", cue_list, card_cue)
            # the still at the end: whatever the timeline runs past its last shot (the card itself
            # mostly lies over that shot)
            video_end = max(v.at_ms + (v.out_ms - v.in_ms) for v in timeline.video)
            hold = max(0, timeline.duration_ms - video_end) / 1000
            vf = f"tpad=stop_mode=clone:stop_duration={hold},{_subtitles(Path(tmp))}"
            total = timeline.duration_ms / 1000
            fade = timeline.fade_out_ms / 1000
            if fade:  # end softly instead of cutting off mid-gesture
                vf += f",fade=t=out:st={total - fade:.3f}:d={fade:.3f}"
            sound = cut
            if timeline.canvas.voice_gate and _gate_voice(cut, Path(tmp) / "voice.wav"):
                sound = Path(tmp) / "voice.wav"
            # Two-pass loudness: measure the padded audio first, then apply the exact correction.
            # One pass guesses on the fly and lands ±1–2 LU off on short clips (−15.2 on a 15 s clip).
            target = f"I={timeline.canvas.lufs:g}:TP=-1.5:LRA=11"
            m = _loudness(sound, f"apad=pad_dur={hold},loudnorm={target}:print_format=json")
            af = f"apad=pad_dur={hold},loudnorm={target}"
            tail = f",afade=t=out:st={total - fade:.3f}:d={fade:.3f}" if fade else ""
            if m and all(_finite(m.get(k)) for k in ("input_i", "input_tp", "input_lra", "input_thresh")):
                # silence measures as -inf, which loudnorm refuses as an input: then one pass
                af += (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
                       f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
            af += tail
            _sweep(out_dir)
            with _writing(final) as part:
                _run([common.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-i", "cut.mov",
                      "-i", sound.name, "-map", "0:v", "-map", "1:a", "-vf", vf, *enc, "-af", af, "-ar", "48000", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                      str(part.resolve())], cwd=tmp)
        path = final.relative_to(ROOT) if final.is_relative_to(ROOT) else final
        return RenderResult(run_id=timeline.run_id, timeline_version=timeline.version,
                            path=str(path).replace("\\", "/"), reused_shots=reused)

    def measure(self, path: str) -> Measured:
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        info = common.probe(p)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        num, den = (int(x) for x in v["r_frame_rate"].split("/"))
        stats = _loudness(p, "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json") or {}
        r = subprocess.run([common.ffmpeg_bin(), "-hide_banner", "-nostats", "-i", str(p), "-an", "-vf",
                            "scale=270:480,freezedetect=n=-60dB:d=0.5,blackdetect=d=0.2:pix_th=0.06", "-f", "null", "-"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        still = re.findall(r"(?:freeze_start|black_start):\s*([\d.]+)", r.stderr)
        length = float(info["format"]["duration"])
        frozen = [_ms(t) for t in still if float(t) < length - 0.6]  # the fade at the very end is black on purpose
        return Measured(duration_ms=_ms(info["format"]["duration"]), fps=num / den, width=v["width"],
                        height=v["height"], lufs=float(stats["input_i"]) if "input_i" in stats else None,
                        peak_db=float(stats["input_tp"]) if "input_tp" in stats else None, frozen_ms=frozen)


@dataclass
class NoTTS:
    def speak(self, run_id, lines, voice):
        raise NotImplementedError("no TTS service chosen yet (material mode); open question")


@dataclass
class WindowsTTS:
    """Local speech with Windows voices by default and an optional VoxCPM2 clone.

    Each voice caches one WAV per line for reuse on later renders.
    """

    voice: str = "Microsoft Huihui Desktop"
    out: Path = ROOT / "pilot" / "work" / "tts"

    def speak(self, run_id, lines, voice=None):
        if voice == "voxcpm2":
            from .tts_clone import synthesize

            waves = synthesize(self.out, [line.text for line in lines], common.gpu_slot)
            return [self._clip(wav, line.text) for wav, line in zip(waves, lines, strict=True)]

        voice = voice or self.voice
        script = Path(__file__).with_name("tts_windows.ps1")
        self.out.mkdir(parents=True, exist_ok=True)
        clips = []
        for line in lines:
            key = hashlib.sha256(f"{voice}|{line.text}".encode()).hexdigest()[:16]
            wav = self.out / f"{key}.wav"
            if not wav.exists():
                with tempfile.TemporaryDirectory(dir=self.out) as tmp:  # same drive, so the rename below works
                    txt = Path(tmp) / "line.txt"
                    txt.write_text(line.text, encoding="utf-8")
                    part = Path(tmp) / "line.wav"
                    _run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script,
                          "-TextFile", txt, "-OutFile", part, "-Voice", voice])
                    os.replace(part, wav)
            clips.append(self._clip(wav, line.text))
        return clips

    @staticmethod
    def _clip(wav: Path, text: str) -> AudioItem:
        first, last = _voiced(wav)
        return AudioItem(kind="voice", asset_id=wav.relative_to(ROOT).as_posix(),
                         in_ms=max(0, first - 40), out_ms=last + pause_after(text), at_ms=0)


def _voiced(wav: Path) -> tuple[int, int]:
    """(first, last) ms where the voice is heard in a WAV: the engine pads every line with silence."""
    import wave

    import numpy as np

    with wave.open(str(wav), "rb") as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    hop = max(1, sr // 100)  # 10 ms
    n = len(x) // hop
    if not n:
        return 0, max(1, len(x) * 1000 // max(sr, 1))
    level = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    on = np.flatnonzero(level > level.max() * 0.03)
    return (int(on[0]) * 10, int(on[-1]) * 10 + 10) if len(on) else (0, n * 10)
