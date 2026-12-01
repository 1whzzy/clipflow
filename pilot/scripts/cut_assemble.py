"""Cut the segments listed in segments.json and join them into one vertical 1080x1920 MP4.

Each segment is re-encoded (frame-accurate cuts), fitted into 1080x1920 (scaled, with blurred
fill if the source is not 9:16), given a short audio fade at each edge, then concatenated in list order.

Example:
  python cut_assemble.py pilot/work/replay/segments.json --out pilot/work/replay/cut.mp4
"""
import argparse
import tempfile
from pathlib import Path

import common

W, H = 1080, 1920
FADE = 0.08  # seconds of audio fade at each cut, hides clicks


def fit_filter():
    # Fill the frame with a blurred, cropped copy, then put the whole picture on top, centred.
    return (
        f"[0:v]split[a][b];"
        f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=20:2[bg];"
        f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps=30,format=yuv420p[v]"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segments")
    p.add_argument("--source", help="override the source video in segments.json")
    p.add_argument("--out", help="output mp4 (default: cut.mp4 next to segments.json)")
    args = p.parse_args()

    data = common.load_json(args.segments)
    source = args.source or data["source"]
    out = Path(args.out) if args.out else Path(args.segments).with_name("cut.mp4")
    ffmpeg = common.ffmpeg_bin()
    enc = common.video_encoder_args()

    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for n, seg in enumerate(data["segments"], 1):
            dur = seg["end"] - seg["start"]
            part = Path(tmp) / f"part{n:02d}.mp4"
            afilter = f"afade=t=in:d={FADE},afade=t=out:st={max(0, dur - FADE):.3f}:d={FADE}"
            common.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{seg['start']:.3f}", "-t", f"{dur:.3f}", "-i", source,
                "-filter_complex", fit_filter() + f";[0:a]{afilter},aresample=48000[a]",
                "-map", "[v]", "-map", "[a]", *enc, "-c:a", "aac", "-b:a", "160k", str(part),
            ])
            parts.append(part)
        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        out.parent.mkdir(parents=True, exist_ok=True)
        common.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", listing, "-c", "copy", "-movflags", "+faststart", out])

    total = float(common.probe(out)["format"]["duration"])
    print(f"wrote {out} ({total:.1f}s, {len(parts)} segments)")


if __name__ == "__main__":
    main()
