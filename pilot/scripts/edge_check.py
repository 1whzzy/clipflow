"""Listen to each line of a narration as it was cut, and move the cuts that don't sound like their words
(clipflow/edges.py decides; this only listens).

    python pilot/scripts/edge_check.py jobs.json out.json      (a subprocess: one Whisper load, freed after)

jobs.json: [{"asset": path, "start": ms, "end": ms, "line": text}] → out.json: one result each, as edges.fix
returns it. Every cut is heard five ways (whole with and without a prompt, its first and last seconds alone,
and with the audio around it): one hearing varies and invents, so a finding needs several to agree.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import common

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from clipflow import edges  # noqa: E402

RATE = 16000
PAD = 0.5  # silence around the cut: right at the edge of its input the recognizer drops or invents words
PROMPT = "以下是普通话的句子。"
CONTEXT_MS = 3000  # audio read around each cut, for moving it
AROUND_MS = 1500  # heard with it, for where its words really are
EDGE_MS = 2600  # heard alone at each end


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("out")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--parent-pid", type=int)
    p.add_argument("-v", action="store_true", help="print every hearing")
    args = p.parse_args()
    common.watch_parent(args.parent_pid)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    audio = []
    for j in jobs:  # disk work, before the GPU slot
        t0 = max(0, j["start"] - CONTEXT_MS)
        raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{t0 / 1000:.3f}", "-t",
                              f"{(j['end'] + CONTEXT_MS - t0) / 1000:.3f}", "-i", j["asset"], "-vn", "-ac", "1", "-ar",
                              str(RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        audio.append((t0, np.frombuffer(raw, np.float32)))

    common.add_cuda_dll_dirs()
    from faster_whisper import WhisperModel

    out = []
    with common.gpu_slot("edge check"):
        model = WhisperModel(common.resolve_whisper_model(args.model), device="cuda", compute_type="float16",
                             download_root=str(common.ROOT / "models"))
        for j, (t0, x) in zip(jobs, audio, strict=True):
            r = check(model, j, t0, x, args.v)
            out.append(r)
            print(f"{r['status']} {j['start']}->{r['start']} {j['end']}->{r['end']} {r['note']}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def check(model, job, t0, x, verbose=False) -> dict:
    heard: dict = {}  # each distinct stretch once
    silence = np.zeros(int(PAD * RATE), np.float32)

    def part(a, b):
        return x[max(0, int((a - t0) * RATE / 1000)):max(0, int((b - t0) * RATE / 1000))]

    def ask(a, b, prompt=None, words=False):
        a = max(a, t0)
        segments, _ = model.transcribe(np.concatenate([silence, part(a, b), silence]), language="zh", beam_size=2,
                                       temperature=0.0, word_timestamps=words, initial_prompt=prompt,
                                       condition_on_previous_text=False)
        segments = list(segments)
        timed = [(w.word, a + (w.start - PAD) * 1000, a + (w.end - PAD) * 1000) for s in segments for w in s.words or []]
        return "".join(s.text for s in segments), timed

    def listen(a, b):
        for key, args in ((("w", a, b), (a, b, PROMPT)), (("n", a, b), (a, b)), (("h", a), (a, a + min(EDGE_MS, b - a))),
                          (("t", b), (b - min(EDGE_MS, b - a), b))):
            if key not in heard:
                heard[key] = ask(*args)[0]
        if "around" not in heard:  # once: the words around it don't move with the cut
            heard["around"] = ask(job["start"] - AROUND_MS, job["end"] + AROUND_MS, PROMPT, words=True)[1]
        if verbose:
            print("   ", a, b, [heard[k] for k in (("w", a, b), ("n", a, b), ("h", a), ("t", b))])
        return edges.Verdict(job["line"], [heard["w", a, b], heard["n", a, b]], heard["h", a], heard["t", b],
                             heard["around"], a, b)

    def level(a, b):
        y, n = part(a, b), RATE // 100
        y = y[:len(y) // n * n].reshape(-1, n)
        return 10 * np.log10((y * y).mean(axis=1) + 1e-10)

    return edges.fix(job["start"], job["end"], listen, level)


if __name__ == "__main__":
    main()
