"""Listen to each line of a narration as it was cut, and move the cuts that don't sound like their words
(clipflow/edges.py decides; this only listens).

    python pilot/scripts/edge_check.py jobs.json out.json
    python pilot/scripts/edge_check.py --serve     (stays loaded: one JSON request per line in, one answer out)

jobs.json: [{"asset": path, "start": ms, "end": ms, "line": text}] → out.json: one result each, as edges.fix
returns it. All lines are worked on side by side and whatever they need to hear goes to the GPU as one batch
(2026-12-01: one by one it took 30-55 s a video, the GPU mostly idle). Every cut is heard five ways (whole with
and without a prompt, its first and last seconds alone, and with the audio around it): one hearing varies and
invents, so a finding needs several to agree.
"""
import argparse
import bisect
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
BATCH = 16  # more fills the 16 GB card when several videos are made; hearings at once
MAX_TOKENS = 160  # a 15 s stretch is about 100: more is the recognizer repeating itself
TOKENS_PER_S = 14  # longer stretches get this many a second (a finished line of 23 s at 1.25x was heard only to its
# middle under 160, and its end reported missing, 2026-12-03); the recognizer takes at most 440
LONGEST = 28.0  # seconds: longer hearings go through the one-at-a-time recognizer
IDLE_S = 300  # the server frees the GPU after this long without work


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="?")
    p.add_argument("out", nargs="?")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--model", default="large-v3")
    p.add_argument("--parent-pid", type=int)
    p.add_argument("-v", action="store_true", help="print every hearing")
    args = p.parse_args()
    common.watch_parent(args.parent_pid)
    if args.serve:
        return serve(args.model)
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    audio = read_audio(jobs)  # disk work, before the GPU slot
    with common.gpu_slot("edge check"):
        out = check_all(load(args.model), jobs, audio, args.v)
    for j, r in zip(jobs, out, strict=True):
        print(f"{r['status']} {j['start']}->{r['start']} {j['end']}->{r['end']} {r['note']}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def serve(name: str) -> None:
    """Requests {"jobs": [...]} on stdin, answers {"out": [...]} or {"error": text} on stdout, one JSON per
    line. Ends when stdin closes or after IDLE_S without work."""
    answers = sys.stdout
    sys.stdout = sys.stderr  # nothing else may print between the answers
    state = {"last": time.monotonic(), "busy": False}

    def idle():
        while True:
            time.sleep(5)
            if not state["busy"] and time.monotonic() - state["last"] > IDLE_S:
                os._exit(0)

    threading.Thread(target=idle, daemon=True).start()
    model = None
    with ThreadPoolExecutor(1) as pool:
        loading = pool.submit(load, name)
        for line in sys.stdin.buffer:
            state["busy"] = True
            try:
                jobs = json.loads(line)["jobs"]
                audio = read_audio(jobs)
                model = model or loading.result()
                # one Whisper job on the GPU at a time, machine-wide: three videos listening at once filled the
                # 16 GB card and made every step about ten times slower (2026-12-02)
                with common.gpu_slot("edge check"):
                    answer = {"out": check_all(model, jobs, audio)}
            except Exception as e:  # noqa: BLE001
                answer = {"error": f"{type(e).__name__}: {e}"[:300]}
            answers.write(json.dumps(answer) + "\n")
            answers.flush()
            state.update(last=time.monotonic(), busy=False)


def load(name: str):
    common.add_cuda_dll_dirs()
    from faster_whisper import WhisperModel

    return WhisperModel(common.resolve_whisper_model(name), device="cuda", compute_type="float16",
                        download_root=str(common.ROOT / "models"))


def read_audio(jobs: list[dict]) -> list[tuple]:
    def one(j):
        t0 = max(0, j["start"] - CONTEXT_MS)
        raw = subprocess.run([common.ffmpeg_bin(), "-v", "error", "-ss", f"{t0 / 1000:.3f}", "-t",
                              f"{(j['end'] + CONTEXT_MS - t0) / 1000:.3f}", "-i", j["asset"], "-vn", "-ac", "1", "-ar",
                              str(RATE), "-f", "f32le", "-"], capture_output=True, check=True,
                             stdin=subprocess.DEVNULL).stdout
        return t0, np.frombuffer(raw, np.float32)

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(one, jobs))


class Ears:
    """Hears many stretches at once. `active` callers work side by side; each asks for what it needs and waits.
    When all that are left are waiting, everything asked for goes to the GPU together."""

    def __init__(self, model, active: int):
        self.model = model
        self.active, self.asked, self.cond = active, [], threading.Condition()
        self._many = None

    def voice(self, x):
        """Speech probability per 32 ms (Silero, on the CPU): it hears a pause through the music."""
        try:
            from faster_whisper.vad import get_vad_model

            with self.cond:
                return get_vad_model()(np.array(x[:len(x) // 512 * 512], dtype=np.float32)).reshape(-1)
        except Exception:  # noqa: BLE001  (then by loudness alone)
            return None

    def done(self) -> None:
        with self.cond:
            self.active -= 1
            self.cond.notify_all()

    def hear(self, asks: list[tuple]) -> list[list]:
        """asks: (samples, prompt, words) → for each, its segments as (text, [(word, start s, end s)])."""
        got: dict = {}
        with self.cond:
            self.asked.append((asks, got))
            while not got:
                if self.asked and len(self.asked) >= self.active:  # everyone waits: this thread runs the batch
                    now, self.asked = self.asked, []
                    try:
                        self._run(now)
                    except Exception as e:  # noqa: BLE001  every caller in the batch gets it
                        for _, g in now:
                            g["error"] = e
                    self.cond.notify_all()
                else:
                    self.cond.wait()
        if "error" in got:
            raise got["error"]
        return got["out"]

    def _run(self, now: list) -> None:
        flat = [ask for asks, _ in now for ask in asks]
        out: list = [None] * len(flat)
        for prompt, words in dict.fromkeys((p, w) for _, p, w in flat):
            ids = [n for n, (_, p, w) in enumerate(flat) if (p, w) == (prompt, words)]
            short = [n for n in ids if len(flat[n][0]) <= LONGEST * RATE]
            for n, heard in zip(short, self.batch([flat[n][0] for n in short], prompt, words), strict=True):
                out[n] = heard
            for n in set(ids) - set(short):
                out[n] = self.single(flat[n][0], prompt, words)
        k = 0
        for asks, got in now:
            got["out"] = out[k:k + len(asks)]
            k += len(asks)

    def single(self, x, prompt, words: bool) -> list:
        segments, _ = self.model.transcribe(x, language="zh", beam_size=2, temperature=0.0, word_timestamps=words,
                                            initial_prompt=prompt, condition_on_previous_text=False)
        return [(s.text, [(w.word, w.start, w.end) for w in s.words or []]) for s in segments]

    def batch(self, parts: list, prompt, words: bool) -> list[list]:
        """The parts laid end to end, each recognized on its own (`clip_timestamps`), all at once."""
        if not parts:
            return []
        if self._many is None:
            from faster_whisper import BatchedInferencePipeline

            self._many = BatchedInferencePipeline(model=self.model)
        step, starts, padded, at = RATE // 100, [], [], 0
        for x in parts:  # whole hundredths of a second, the unit segments are placed in
            n = -(-len(x) // step) * step
            padded.append(np.pad(x, (0, n - len(x))))
            starts.append(at)
            at += n
        clips = [{"start": a / RATE, "end": (a + len(x)) / RATE} for a, x in zip(starts, padded, strict=True)]
        segments, _ = self._many.transcribe(np.concatenate(padded), language="zh", beam_size=2, temperature=0.0,
                                            word_timestamps=words, initial_prompt=prompt, without_timestamps=False,
                                            clip_timestamps=clips, batch_size=BATCH,
                                            max_new_tokens=min(440, max(MAX_TOKENS, int(max(map(len, padded)) / RATE * TOKENS_PER_S))))
        out: list[list] = [[] for _ in parts]
        marks = [a // step for a in starts]
        for s in segments:
            if s.no_speech_prob > 0.6 and s.avg_logprob < -1:  # as the one-at-a-time recognizer does
                continue
            k = bisect.bisect_right(marks, s.seek + 1) - 1
            t = starts[k] / RATE
            out[k].append((s.text, [(w.word, w.start - t, w.end - t) for w in s.words or []]))
        return out


def check_all(model, jobs: list[dict], audio: list[tuple], verbose: bool = False) -> list[dict]:
    if not jobs:
        return []
    ears = Ears(model, len(jobs))

    def one(args):
        try:
            return check(ears, *args, verbose)
        finally:
            ears.done()

    with ThreadPoolExecutor(len(jobs)) as pool:
        return list(pool.map(one, [(j, t0, x) for j, (t0, x) in zip(jobs, audio, strict=True)]))


def check(ears: Ears, job: dict, t0: int, x, verbose: bool = False) -> dict:
    heard: dict = {}  # each distinct stretch once
    silence = np.zeros(int(PAD * RATE), np.float32)
    db = edges.loudness(x, RATE, ears.voice(x))

    def part(a, b):
        return x[max(0, int((a - t0) * RATE / 1000)):max(0, int((b - t0) * RATE / 1000))]

    def listen(a, b):
        return listen_many([(a, b)])[0]

    def listen_many(cuts):
        # the words around it once: they don't move with the cut
        want = {"around": (job["start"] - AROUND_MS, job["end"] + AROUND_MS, PROMPT, True)}
        for a, b in cuts:
            edge = min(EDGE_MS, b - a)
            want |= {("w", a, b): (a, b, PROMPT, False), ("n", a, b): (a, b, None, False),
                     ("h", a): (a, a + edge, None, False), ("t", b): (b - edge, b, None, False)}
        todo = {k: (max(p, t0), q, prompt, words) for k, (p, q, prompt, words) in want.items() if k not in heard}
        if todo:
            asks = [(np.concatenate([silence, part(p, q), silence]), prompt, words)
                    for p, q, prompt, words in todo.values()]
            for (k, (p, *_)), segments in zip(todo.items(), ears.hear(asks), strict=True):
                heard[k] = ([(w, p + (s - PAD) * 1000, p + (e - PAD) * 1000) for _, ws in segments for w, s, e in ws]
                            if k == "around" else "".join(text for text, _ in segments))
        if verbose:
            for a, b in cuts:
                print("   ", a, b, [heard[k] for k in (("w", a, b), ("n", a, b), ("h", a), ("t", b))])
        return [edges.Verdict(job["line"], [heard["w", a, b], heard["n", a, b]], heard["h", a], heard["t", b],
                              heard["around"], a, b) for a, b in cuts]

    def level(a, b):
        return db[max(0, int(a - t0) // 10):max(0, int(b - t0) // 10)]

    if job.get("judge"):  # a finished video: nothing to move, only whether each line is heard whole
        v = listen(job["start"], job["end"])
        found = {"start": job["start"], "end": job["end"], "status": "ok" if v.ok else "bad" if v.known else "unsure",
                 "note": v.note(), "heard": v.heard}
        if not job.get("final"):
            loud = [w for w, t in (("开头", job["start"]), ("结尾", job["end"]))
                    if not edges.in_silence(level, t, job["start"], job["end"])]
            if loud:
                found.update(status="bad", note="；".join([found["note"], *(f"{w}没有停顿，会切在字上" for w in loud)]).strip("；"))
    else:
        found = edges.fix(job["start"], job["end"], listen, level, listen_many)
    return {**found, "chars": edges.char_times(job["line"], [
        w for w in heard["around"] if found["start"] - 200 <= w[1] and w[2] <= found["end"] + 200])}


if __name__ == "__main__":
    main()
