"""Transcribe a video (or time windows of it) to a timestamped Chinese transcript.

Outputs, next to --out (default: pilot/work/<video name>/):
  <name>.json  segments with absolute source timestamps (seconds); with --words, each segment
               also has word timestamps
  <name>.txt   one line per segment, "[hh:mm:ss.mmm-hh:mm:ss.mmm] text", easy to read and search

Examples:
  python transcribe.py D:/footage/2026-11-15.mp4 --start 1:10:00 --end 1:50:00
  python transcribe.py replay.mp4 --windows 690-950,1280-1520 --words --name words
"""
import argparse
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import common


def extract_audio(video, start, end, wav_path):
    cmd = [common.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y"]
    if start:
        cmd += ["-ss", str(start)]
    if end:
        cmd += ["-to", str(end)]
    cmd += ["-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)]
    # -ss/-to before -i seek on the input, so times stay absolute to the source file
    common.run(cmd)


def load_wav(path):
    """Read the 16 kHz mono PCM WAV from extract_audio as float32 in [-1, 1].
    Passing an array avoids faster-whisper's PyAV decoder, which breaks with PyAV 19."""
    import wave

    import numpy as np
    with wave.open(str(path), "rb") as w:
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


PROMPT = "以下是直播带货的普通话内容，请使用简体中文。"
HOTWORDS = (
    "羽绒服 白鸭绒 鹅绒 充绒量 狐狸毛 兔毛 门襟 大身 同色系 定染 "
    "拉链 双拉头 磁吸扣 摁扣 防风 下摆 版型 显瘦 显高 卡码 正码 "
    "小码 往小拍 拖地裤 针织衫 三角区 尴尬线 泡芙 微喇 干洗店 氛围感"
)


def is_prompt_echo(text):
    rest = text
    for p in ("请使用简体中文", "以下是直播带货的普通话内容"):
        rest = rest.replace(p, "")
    return not re.sub(r"[\s，。！？、,.!?;；:：]", "", rest)


def thin(rows, seconds):
    """Far fewer words than anybody speaks in this time (a selling stretch has 4-5 characters a second)."""
    return seconds > 8 and sum(len(r["text"]) for r in rows) < 1.2 * seconds


def rows_of(engine, extra, audio, start, language, words):
    """One window's segments, their times moved onto the whole replay (`start` seconds in). At module level, all it
    uses passed in: inside the loop it closed over that window's audio and start (architect's review F-09)."""
    out = []
    segments, info = engine.transcribe(audio, language=language, vad_filter=True, beam_size=5,
                                       word_timestamps=words, hotwords=HOTWORDS, **extra)
    for seg in segments:
        text = seg.text.strip()
        if is_prompt_echo(text):  # Whisper repeating its prompt over music or silence
            continue
        row = {"start": round(seg.start + start, 2), "end": round(seg.end + start, 2), "text": text}
        if words and seg.words:
            row["words"] = [{"start": round(w.start + start, 2), "end": round(w.end + start, 2), "word": w.word}
                            for w in seg.words]
        out.append(row)
    return out, info.duration


def parse_windows(text):
    out = []
    for part in text.split(","):
        a, b = part.split("-")
        out.append((float(a), float(b)))
    return out


def main():
    # progress lines go to a worker's log; on a Chinese Windows that is GBK, which can't print every
    # character Whisper returns (a U+FFFD killed a finished 6-hour transcription, 2026-11-28)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--start", help="window start (seconds or hh:mm:ss)")
    p.add_argument("--end", help="window end (seconds or hh:mm:ss)")
    p.add_argument("--windows", help="several windows in seconds, 'a-b,c-d' (one model load for all)")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--language", default="zh")
    p.add_argument("--out", help="output folder")
    p.add_argument("--words", action="store_true",
                   help="also keep word timestamps (needed for exact cuts and caption timing)")
    p.add_argument("--name", default="transcript", help="output file name without extension")
    p.add_argument("--parent-pid", type=int, help="end when this process is gone (the worker that started us)")
    p.add_argument("--batch", type=int, default=int(os.environ.get("WHISPER_BATCH", "0")),
                   help="batched inference with this batch size (0 = one chunk at a time)")
    args = p.parse_args()
    common.watch_parent(args.parent_pid)

    video = Path(args.video)
    if args.windows:
        windows = parse_windows(args.windows)
    else:
        windows = [(common.parse_ts(args.start) or 0.0, common.parse_ts(args.end))]
    out_dir = Path(args.out) if args.out else common.ROOT / "pilot" / "work" / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    common.add_cuda_dll_dirs()
    from faster_whisper import WhisperModel

    t0 = time.time()
    rows, total_audio = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        wavs = []
        for n, (start, end) in enumerate(windows):  # reading the replay is disk work: before the GPU slot
            wav = Path(tmp) / f"audio{n}.wav"
            extract_audio(video, start, end, wav)
            wavs.append(wav)
        with common.gpu_slot(video.name):  # one Whisper job on the GPU at a time (common.gpu_slot)
            model = WhisperModel(common.resolve_whisper_model(args.model), device="cuda", compute_type="float16",
                                 download_root=str(common.ROOT / "models"))
            if args.batch:  # chunks side by side: 4.5x faster on long replays (10 min of audio: 26 s, not 117)
                from faster_whisper import BatchedInferencePipeline

                # No prompt here: in batched mode it is repeated for every chunk, and the model then
                # stopped early and lost over half the text. Without it the output was still
                # Simplified Chinese, 0.95 similar to one-at-a-time, minus most filler sounds, plus
                # an occasional missed short phrase. So: the full-replay pass (finding products) only;
                # the word-timed pass over selling stretches stays exact (2026-11-28 benchmark).
                engine = BatchedInferencePipeline(model=model)
                extra = {"batch_size": args.batch, "without_timestamps": False, "initial_prompt": None}
            else:
                engine, extra = model, {"initial_prompt": PROMPT}
            for (start, _end), wav in zip(windows, wavs, strict=True):
                audio = load_wav(wav)
                found, duration = rows_of(engine, extra, audio, start, args.language, args.words)
                if args.words and thin(found, duration):
                    # one chunk at a time with the prompt heard only the music (subtitle credits, or nothing)
                    # where the batched pass heard her: 10.31.5, 2026-11-30
                    from faster_whisper import BatchedInferencePipeline

                    again, _ = rows_of(BatchedInferencePipeline(model=model),
                                       {"batch_size": 4, "without_timestamps": False, "initial_prompt": None},
                                       audio, start, args.language, args.words)
                    if sum(len(r["text"]) for r in again) > sum(len(r["text"]) for r in found):
                        found = again
                rows += found
                for row in found:
                    print(f"[{common.fmt_ts(row['start'])}] {row['text']}", flush=True)
                total_audio += duration

    common.save_json(out_dir / f"{args.name}.json", {
        "source": str(video.resolve()), "windows": windows, "model": args.model,
        "duration": total_audio, "words": args.words, "segments": rows,
    })
    lines = [f"[{common.fmt_ts(r['start'])}-{common.fmt_ts(r['end'])}] {r['text']}" for r in rows]
    (out_dir / f"{args.name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{len(rows)} segments, {total_audio:.0f}s of audio in {time.time() - t0:.0f}s")
    print(f"wrote {out_dir / (args.name + '.json')}")


if __name__ == "__main__":
    main()
