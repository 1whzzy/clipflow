"""A music bed under her voice, as the shop's editors put under theirs (2026-12-04: two of the three reference edits carry a
stereo music layer at -21..-23 dB beside a mono voice; their pauses sit near -20 dB where ours fell to -41 dB).

The tracks are the shop's own licensed music, dropped into `paths.music` (config.yaml); none is bundled or downloaded.
With the folder empty, videos go out as before, voice only. The bed is looped or cut to the video, faded in and out,
set MUSIC_UNDER_DB under the voice, and dips further while she speaks (sidechain), so every word stays clear.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIO = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg"}
MUSIC_UNDER_DB = 11.0  # the bed under the voice (the references: their pauses ~11-12 dB under her words)
FADE_IN_S, FADE_OUT_S = 0.8, 1.5


def music_dir() -> Path:
    """`paths.music` from config.yaml; footage/music when it isn't set."""
    try:
        text = (ROOT / "config.yaml").read_text(encoding="utf-8")
        m = re.search(r"^\s*music:\s*([^#\n]+)", text, re.M)
        if m and m.group(1).strip():
            return Path(m.group(1).strip())
    except OSError:
        pass
    return ROOT / "footage" / "music"


def tracks(folder: Path | None = None) -> list[Path]:
    folder = folder or music_dir()
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO) if folder.is_dir() else []


def pick(run_id: str, found: list[Path]) -> Path | None:
    """One track per video, the same one when the video is made again (so a re-render sounds the same)."""
    if not found:
        return None
    return found[int(hashlib.sha256(run_id.encode()).hexdigest(), 16) % len(found)]


def _lufs(ffmpeg: str, path: Path) -> float | None:
    err = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-af", "loudnorm=print_format=json",
                          "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S)
    try:
        value = float(json.loads(m.group(0))["input_i"]) if m else None
    except (ValueError, KeyError):
        return None
    return value if value is not None and value > -70 else None


def with_bed(ffmpeg: str, voice: Path, track: Path, total_s: float, voice_lufs: float, out: Path) -> Path:
    """`voice` (48 kHz) with `track` under it, written to `out`; the loudness of the mix is settled afterwards."""
    level = _lufs(ffmpeg, track)
    gain = (voice_lufs - MUSIC_UNDER_DB) - level if level is not None else -24.0
    bed = (f"[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total_s:.3f},asetpts=PTS-STARTPTS,"
           f"volume={gain:.2f}dB,afade=t=in:st=0:d={FADE_IN_S},afade=t=out:st={max(0.0, total_s - FADE_OUT_S):.3f}:"
           f"d={FADE_OUT_S}[bed]")
    graph = (f"[0:a]aformat=channel_layouts=stereo,asplit=2[v][key];{bed};"
             "[bed][key]sidechaincompress=threshold=0.1:ratio=3:attack=20:release=400[ducked];"
             "[v][ducked]amix=inputs=2:normalize=0:duration=first[out]")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(voice), "-stream_loop", "-1",
                    "-i", str(track), "-filter_complex", graph, "-map", "[out]", "-ar", "48000", "-c:a", "pcm_s16le",
                    str(out)], check=True, capture_output=True, stdin=subprocess.DEVNULL)
    return out
