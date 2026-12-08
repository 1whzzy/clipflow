"""Where a quote's sound really starts and ends, read from the audio: a voice-activity model first,
the loudness of 10 ms frames to place the cut and as the fallback.

Word timestamps are 100-300 ms off. Cutting near them (padded, then nudged to the quietest 10 ms in a
small window) still let listeners hear the end of the previous line or a breath at the start of a quote,
or lost the last syllable under the fade (2026-11-28 review of a 人间晚秋 clip). Here:

- start: the voice's onset (the first frame that rises to speech level, searched from just after the
  previous word), and the cut 30 ms before it, inside the quiet before the onset. Nothing earlier is
  kept, so neither the previous word's tail nor a breath before the onset is heard.
- end: the last syllable is followed until it has died away (below the quiet level for 40 ms), and the
  cut lands 30 ms into that quiet, before anything rises again (a breath, the next word). Where the
  anchor runs straight on into the next words there is no quiet: the cut goes to the softest moment
  before them.

`speech` is the quote's own level (80th percentile of its frames), so a quiet anchor and a loud one are
judged alike.

Loudness alone was not enough (measured the same day): the live room's background music sits about as
loud as a softly spoken syllable, so the end of the previous word passed for the quote's first syllable.
The recognizer's word times were off by up to ~400 ms right at these boundaries. A voice-activity model
(Silero, shipped with faster-whisper; `voice` = speech probability per 32 ms) hears the gap between two
words through the music: the start goes into the gap nearest the first word, the end into the gap after
the last word, each at the gap's quietest 10 ms. Only where she runs straight on (no gap) do the loudness
rules below decide.
"""
import numpy as np

VOICE_MS = 32  # Silero's frame
VOICED = 0.5  # speech probability above which she is speaking

FRAME_MS = 10
ONSET_DB = 16  # within this of the quote's level: speaking (soft initials such as s/sh/f included)
QUIET_DB = 20  # this far below it: quiet (pauses, decays, most breaths)
HOLD = 4  # frames a decay must stay quiet to count as ended
LEAD_MS = 50  # cut this long before the onset
AIR_MS = 70  # and this long into the quiet after the last syllable (30 + 30 left 60 ms of silence at a join, under
# the 64-96 ms the editors' pauses usually are, 2026-12-03)
SEARCH_BACK_MS = 500  # how far before the first word's timestamp the onset may be
SEARCH_ON_MS = 700  # how far after the last word's timestamp the decay may run


BLIP_MS = 64  # a voiced blip this short inside a pause (a click, the music) doesn't end the pause


def gaps(voice: np.ndarray, t0: int) -> list[tuple[int, int]]:
    """[(start_ms, end_ms)] of the stretches where nobody is speaking (probability below VOICED). Pieces
    split by a blip of at most BLIP_MS are one gap: taking the first piece as the gap cut off a quote's
    first word and kept 300 ms of dead air (「…开好咯 | 你去搭时装款」, 2026-11-28)."""
    out, run = [], None
    for k, p in enumerate([*voice, 1.0]):
        if p < VOICED and run is None:
            run = k
        elif p >= VOICED and run is not None:
            a, b = t0 + run * VOICE_MS, t0 + k * VOICE_MS
            if out and a - out[-1][1] <= BLIP_MS:
                out[-1] = (out[-1][0], b)
            else:
                out.append((a, b))
            run = None
    return out


def bounds(e: np.ndarray, t0: int, first_start: int, last_end: int, prev_end: int | None = None,
           next_start: int | None = None, voice: np.ndarray | None = None) -> tuple[int, int]:
    """(start_ms, end_ms) of the quote. `e`: dB per 10 ms frame from `t0` ms; `voice`: speech probability
    per 32 ms from `t0` (optional); the word times are the recognizer's; `prev_end` / `next_start` the
    neighbouring words' (None at the edges of speech)."""
    start, end = _by_energy(e, t0, first_start, last_end, prev_end, next_start)
    if voice is None or not len(voice):
        return start, end

    def quietest(a: int, b: int) -> int:
        ia, ib = max(0, (a - t0) // FRAME_MS), min(len(e), max((a - t0) // FRAME_MS + 1, (b - t0) // FRAME_MS))
        return t0 + (ia + int(np.argmin(e[ia:ib]))) * FRAME_MS if ib > ia else a

    found = [g for g in gaps(voice, t0) if g[1] - g[0] >= VOICE_MS]
    # start: the gap where her voice comes back for the quote. The recognizer was up to ~600 ms early
    # here; a sentence boundary is usually the clearest gap around, so longer and nearer gaps win.
    before = [g for g in found if first_start - 600 <= g[1] <= first_start + 700]
    if before:
        a, b = max(before, key=lambda g: (g[1] - g[0]) - 0.25 * abs(g[1] - first_start))
        start = quietest(max(a, b - 160), b)  # the quiet just before she speaks again
        start = min(start, max(a + 20, b - 90))  # with room before it: cut on the onset it sounded abrupt (2026-11-30)
    # end: the first gap from just before the last word's end on (the recognizer ends words early or late)
    after = [g for g in found if last_end - 300 <= g[0] <= last_end + 600 and g[0] > start + 500]
    if after:
        a, b = min(after, key=lambda g: g[0])
        end = quietest(a + 30, min(b, a + 250))  # the last syllable has died away; not into what comes next
        end = max(end, min(a + 170, b - 60))  # and a short breath before the next line
    return start, max(end, start + FRAME_MS)


def _by_energy(e: np.ndarray, t0: int, first_start: int, last_end: int, prev_end: int | None,
               next_start: int | None) -> tuple[int, int]:
    n = len(e)

    def i(t: int) -> int:
        return max(0, min(n - 1, (t - t0) // FRAME_MS))

    def t(k: int) -> int:
        return t0 + k * FRAME_MS

    body = e[i(first_start):max(i(last_end), i(first_start) + 1)]
    speech = float(np.percentile(body, 80)) if len(body) else float(np.max(e))
    onset_level, quiet = speech - ONSET_DB, speech - QUIET_DB

    # ---- start: the onset, searched from just after the previous word (never inside it)
    lo = i(max(first_start - SEARCH_BACK_MS, (prev_end if prev_end is not None else -10**9) + FRAME_MS))
    hi = i(first_start + 200)
    rises = [k for k in range(max(lo, 5), hi + 1)
             if e[k] >= onset_level and np.max(e[k - 5:k]) < onset_level and np.min(e[k - 5:k]) < quiet
             and k + 3 < n and np.min(e[k:k + 3]) >= quiet]  # out of a real pause, and it holds (a voice)
    # between syllables the level dips but rarely into a 50 ms pause; of the real rises, the one
    # nearest the first word (the recognizer's times are off by ±100-300 ms)
    onset = min(rises, key=lambda k: abs(t(k) - (first_start - 50))) if rises else None
    if onset is None:  # no clear rise: the softest moment around the first word
        k = lo + int(np.argmin(e[lo:hi + 1])) if hi >= lo else i(first_start)
        start = t(k)
    else:
        start = t(onset) - LEAD_MS
        if prev_end is not None:
            start = max(start, prev_end + FRAME_MS)

    # ---- end: follow the last syllable until it has died away
    a = i(last_end - 100)
    limit_t = last_end + SEARCH_ON_MS
    if next_start is not None:
        limit_t = min(limit_t, next_start)
    b = max(a + 1, i(limit_t))
    end = None
    for k in range(i(last_end), b):
        if k + HOLD <= n and np.all(e[k:k + HOLD] < quiet):
            end = t(k) + AIR_MS
            floor = float(np.min(e[k:k + HOLD]))
            for j in range(k + 1, min(k + AIR_MS // FRAME_MS + 1, n)):  # not into a breath / next word
                if e[j] > floor + 4:
                    end = t(j - 1)
                    break
            break
    if end is None:  # runs straight on: the softest moment before the next words
        k = a + int(np.argmin(e[a:b])) if b > a else i(last_end)
        end = t(k)
    if next_start is not None:
        end = min(end, next_start - FRAME_MS)
    return start, max(end, start + FRAME_MS)


def frames_db(samples: np.ndarray, rate: int = 16000) -> np.ndarray:
    """dB per 10 ms frame of mono float samples in [-1, 1]."""
    w = rate * FRAME_MS // 1000
    x = samples[: len(samples) // w * w].reshape(-1, w)
    return 10 * np.log10((x * x).mean(axis=1) + 1e-10)


# ---- the voice track: silence between words -------------------------------------------------------
# Closes in every pause of at least GATE_GAP_MS. Off by default (Canvas.voice_gate): its premise, that the
# reference videos are silent between words, was a measuring mistake (their end cards were counted).
GATE_GAP_MS = 120  # shorter pauses stay open: closing and reopening inside a phrase sounds choppy
GATE_HOLD_MS = 90  # stays open this long into a pause, for the last syllable's decay
GATE_LEAD_MS = 60  # and opens this long before the voice returns, for the onset (s/sh/f)
GATE_RAMP_MS = 30


def gate(voice: np.ndarray, n: int, rate: int) -> np.ndarray:
    """Gain per sample (0…1) for `n` samples at `rate` Hz: 0 inside the pauses of the voice-model
    output `voice` (speech probability per VOICE_MS, from sample 0), 1 while she speaks, with short
    ramps. Pauses at the very start and end close completely."""
    g = np.ones(n, np.float32)
    total = n * 1000 // rate
    ramp = max(1, GATE_RAMP_MS * rate // 1000)
    for a, b in gaps(voice, 0):
        b = min(b, total)
        if b - a < GATE_GAP_MS and 0 < a and b < total:
            continue
        lo = 0 if a <= 0 else a + GATE_HOLD_MS
        hi = total if b >= total else b - GATE_LEAD_MS
        if hi <= lo:
            continue
        i, j = lo * rate // 1000, min(n, hi * rate // 1000)
        g[i:j] = 0.0
        if lo > 0:  # fade down into the pause
            k = max(0, i - ramp)
            g[k:i] = np.minimum(g[k:i], np.linspace(1, 0, i - k, endpoint=False, dtype=np.float32))
        if hi < total:  # and back up before the voice
            k = min(n, j + ramp)
            g[j:k] = np.minimum(g[j:k], np.linspace(0, 1, k - j, endpoint=False, dtype=np.float32))
    return g
