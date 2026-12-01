"""Burn captions into the assembled clip.

Takes the transcript lines that fall inside each chosen segment, moves them onto the output
timeline, writes captions.srt, and burns it into the video with a bold Chinese font.

Example:
  python captions.py pilot/work/replay/segments.json pilot/work/replay/transcript.json \
      pilot/work/replay/cut.mp4 --out pilot/work/replay/final.mp4
"""
import argparse
import re
from pathlib import Path

import common

MAX_CHARS = 14  # characters per caption line on a 1080-wide vertical frame


def srt_ts(t):
    t = max(0.0, t)
    h, rem = divmod(int(round(t * 1000)), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_text(text, start, end):
    """Split a long line into caption-sized pieces, sharing the time by character count."""
    text = re.sub(r"\s+", "", text)
    pieces = [p for p in re.split(r"(?<=[，。！？,.!?、])", text) if p]
    chunks = []
    for piece in pieces:
        piece = piece.rstrip("，。,.、")
        while len(piece) > MAX_CHARS:
            tail = piece[MAX_CHARS:]
            if len(tail) <= 4 and tail.isascii():  # e.g. "169": keep it with its line
                break
            cut = MAX_CHARS
            # Don't break inside a number or Latin word ("169", "XL"): move the cut back to its start.
            while 0 < cut < len(piece) and piece[cut - 1].isascii() and piece[cut - 1].isalnum() \
                    and piece[cut].isascii() and piece[cut].isalnum():
                cut -= 1
            if cut == 0:
                cut = MAX_CHARS
            chunks.append(piece[:cut])
            piece = piece[cut:]
        if piece:
            chunks.append(piece)
    total = sum(len(c) for c in chunks) or 1
    out, t = [], start
    for c in chunks:
        d = (end - start) * len(c) / total
        out.append((t, t + d, c))
        t += d
    return out


def build_cues(segments, transcript):
    cues, offset = [], 0.0
    for seg in segments:
        for row in transcript:
            if row["end"] <= seg["start"] or row["start"] >= seg["end"]:
                continue
            s = max(row["start"], seg["start"]) - seg["start"] + offset
            e = min(row["end"], seg["end"]) - seg["start"] + offset
            if e - s < 0.3:
                continue
            cues.extend(split_text(row["text"], s, e))
        offset += seg["end"] - seg["start"]
    return cues


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segments")
    p.add_argument("transcript")
    p.add_argument("video", help="the clip from cut_assemble.py")
    p.add_argument("--out", help="output mp4 (default: final.mp4 next to the clip)")
    p.add_argument("--font", default="Microsoft YaHei")
    p.add_argument("--srt-only", action="store_true", help="write captions.srt and stop")
    args = p.parse_args()

    segs = common.load_json(args.segments)["segments"]
    rows = common.load_json(args.transcript)["segments"]
    video = Path(args.video).resolve()
    out = Path(args.out).resolve() if args.out else video.with_name("final.mp4")
    srt = video.with_name("captions.srt")

    cues = build_cues(segs, rows)
    srt.write_text("".join(f"{i}\n{srt_ts(s)} --> {srt_ts(e)}\n{t}\n\n"
                           for i, (s, e, t) in enumerate(cues, 1)), encoding="utf-8")
    print(f"wrote {srt} ({len(cues)} captions)")
    if args.srt_only:
        return

    style = (f"FontName={args.font},FontSize=16,Bold=1,PrimaryColour=&H00FFFFFF,"
             f"OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=0,Alignment=2,MarginV=60")
    # Run from the caption folder so the subtitles filter gets a plain relative file name
    # (Windows drive letters need awkward escaping inside a filter string).
    common.run([common.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-i", video,
                "-vf", f"subtitles={srt.name}:force_style='{style}'",
                *common.video_encoder_args(), "-c:a", "copy", "-movflags", "+faststart", out],
               cwd=srt.parent)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
