"""Does each line of the narration sound like its words, from the first to the last?

Word times are off by up to a few hundred ms, and where the anchor runs straight on there is no pause to cut
in: 「说了，我们的羽绒服…」, 「好你你很多买回去…」 (2026-11-30). So every quote is listened to as it was cut
(pilot/scripts/edge_check.py), several ways, and what is heard is compared with what its line says. Words that
belong to a neighbour are cut off, clipped words are brought back, and the new cut is listened to again before
it is used. Only the edges move; what is said in between is compared and reported.

Pure functions here: comparing texts and choosing cuts. The listening is in pilot/scripts/edge_check.py.
"""
import re
from difflib import SequenceMatcher

PUNCT = re.compile(r"[\s，。！？、,.!?；;：:“”\"'…~～%％]")
FILLERS = set("呢啊吧呀嘛哈哦嗯呃哎诶啦的了")  # one of these more or less at an edge is how she talks, or a mishearing
VOTES = 2  # this many hearings must agree on stray words before a cut is moved
SAME = str.maketrans("他她祂妳您裏裡麼這個來說對過還沒會們時後為買", "它它它你你里里么这个来说对过还没会们时后为买")
INVENTED = ("请不吝点赞", "明镜与点点", "点点栏目", "字幕", "独播剧场", "television", "请使用简体中文", "以下是")
MIN_MATCH = 0.6  # below this the recognizer didn't hear the line (music, an invented credit): no verdict
INSIDE = 5  # this many characters heard but not in the line (or the reverse): the caption isn't what she says


def plain(text: str) -> str:
    return PUNCT.sub("", re.sub(r"(?<=\d)\.(?=\d)", "点", text or "")).translate(SAME).lower()


def _small(text: str) -> bool:
    """Nothing worth moving a cut for: empty, or a filler or two."""
    return not text or (len(text) <= 2 and set(text) <= FILLERS)


class Compared:
    """How one hearing differs from the line: at its start, at its end, inside."""

    def __init__(self, line: str, heard: str):
        self.line, self.heard = plain(line), plain(heard)
        m = SequenceMatcher(None, self.line, self.heard, autojunk=False)
        self.match = m.ratio()
        self.known = bool(self.heard) and self.match >= MIN_MATCH and not any(w in heard.lower() for w in INVENTED)
        before = after = lost_start = lost_end = ""  # heard but not in the line; in the line but not heard
        self.inside: list[tuple[str, str]] = []  # (in the line, heard)
        ops = m.get_opcodes()
        for n, (tag, a, b, c, d) in enumerate(ops):
            if tag == "equal":
                continue
            said, got = self.line[a:b], self.heard[c:d]
            extra, missing = max(0, len(got) - len(said)), max(0, len(said) - len(got))  # equal length: a mishearing
            if n == 0:
                before, lost_start = got[:extra], said[:missing]
            elif n == len(ops) - 1:
                after, lost_end = got[len(got) - extra:], said[len(said) - missing:]
            elif extra >= INSIDE or missing >= INSIDE:
                self.inside.append((said, got))
        self.stray_start, self.stray_end, self.clipped_start, self.clipped_end = (
            "" if _small(x) else x for x in (before, after, lost_start, lost_end))


def stray_around(line: str, words: list, start: int, end: int) -> tuple[str, str, float | None, float | None]:
    """(words before the line but inside the cut, words after it but inside, when the line starts, when it
    ends), from the words (text, start ms, end ms) of a hearing with the audio around the cut."""
    said, chars = plain(line), []
    for w, a, b in words:
        w = plain(w)
        chars += [(ch, a + (b - a) * k / len(w), a + (b - a) * (k + 1) / len(w)) for k, ch in enumerate(w)]
    heard = "".join(c for c, _, _ in chars)
    blocks = [b for b in SequenceMatcher(None, said, heard, autojunk=False).get_matching_blocks() if b.size >= 2]
    if not blocks or sum(b.size for b in blocks) < MIN_MATCH * len(said):
        return "", "", None, None
    first, last = blocks[0], blocks[-1]
    short = len(said) - (last.a + last.size)
    if first.a > 2 or short > 2:  # its edges weren't recognized: no verdict
        return "", "", None, None
    p, q = max(0, first.b - first.a), min(len(chars), last.b + last.size + short)
    before = "".join(c for c, a, b in chars[:p] if (a + b) / 2 >= start + 60)
    after = "".join(c for c, a, b in chars[q:] if (a + b) / 2 <= end - 60)
    return ("" if _small(before) else before, "" if _small(after) else after, chars[p][1], chars[q - 1][2])


class Verdict:
    """What several hearings of one cut say together: the whole line twice, its first and last seconds alone,
    and with the audio around it. One hearing varies and invents."""

    def __init__(self, line: str, whole: list[str], head: str, tail: str, around: list, start: int, end: int):
        n, h, t = plain(line), plain(head), plain(tail)
        full = [Compared(line, x) for x in whole]
        known = [c for c in full if c.known]
        self.known = bool(known)
        self.best = max(known or full, key=lambda c: c.match)
        self.heard = self.best.heard
        ch, ct = Compared(n[:len(h)], h), Compared(n[max(0, len(n) - len(t)):], t)
        before, after, self.t_start, self.t_end = stray_around(line, around, start, end)
        self.stray_start = _agree([c.stray_start for c in known] + [ch.stray_start if ch.known else "", before])
        self.stray_end = _agree([c.stray_end for c in known] + [ct.stray_end if ct.known else "", after])
        # clipped only when no hearing has it, the edge alone included
        self.clipped_start = min((c.clipped_start for c in known), key=len, default="")
        if self.clipped_start and _has(h[:len(self.clipped_start) + 4], self.clipped_start):
            self.clipped_start = ""
        self.clipped_end = min((c.clipped_end for c in known), key=len, default="")
        if self.clipped_end and _has(t[max(0, len(t) - len(self.clipped_end) - 4):], self.clipped_end):
            self.clipped_end = ""
        self.inside = min((c.inside for c in known), key=len, default=[])

    @property
    def start_ok(self) -> bool:
        return not (self.stray_start or self.clipped_start)

    @property
    def end_ok(self) -> bool:
        return not (self.stray_end or self.clipped_end)

    @property
    def ok(self) -> bool:
        return self.known and self.start_ok and self.end_ok and not self.inside

    def note(self) -> str:
        out = [f"{where}「{text}」" for where, text in (
            ("开头多出", self.stray_start), ("开头少了", self.clipped_start),
            ("结尾多出", self.stray_end), ("结尾少了", self.clipped_end)) if text]
        out += [f"字幕「{a}」实际说的是「{b}」" if a and b else f"有一句「{b}」字幕里没有" if b else f"字幕里的「{a}」没有说"
                for a, b in self.inside]
        return "；".join(out)


def _agree(found: list[str]) -> str:
    """The stray words, when enough hearings report some; the shortest report."""
    got = [x for x in found if x]
    return min(got, key=len) if len(got) >= VOTES else ""


def _has(heard: str, words: str) -> bool:
    """Are most of `words` in what was heard, in order? (The recognizer mishears a character or two.)"""
    blocks = SequenceMatcher(None, words, heard, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) * 2 >= len(words)


def dips(db, t0: int, lo: int, hi: int, step: int = 10, apart: int = 60, most: int = 4) -> list[int]:
    """The quietest moments (ms) between `lo` and `hi`, quietest first, at least `apart` ms from one another.
    `db`: level per `step` ms from `t0`."""
    marks = [(float(db[k]), t0 + k * step) for k in range(len(db)) if lo <= t0 + k * step <= hi]
    out: list[int] = []
    for _, t in sorted(marks):
        if all(abs(t - x) >= apart for x in out):
            out.append(t)
        if len(out) == most:
            break
    return out


def fix(start: int, end: int, listen, level) -> dict:
    """The cut (start, end) that sounds like its line, and what was found. `listen(start, end)` → Verdict;
    `level(a, b)` → dB per 10 ms. A new cut is taken only if, listened to again, that edge is right and
    nothing else got worse."""
    was, now = (start, end), listen(start, end)
    if not now.known:
        return {"start": start, "end": end, "status": "unsure", "note": "没听清这一句，没有核对", "heard": now.heard}

    def good(new, edge: str) -> bool:
        if not new.known or new.best.match < now.best.match - 0.03 or len(new.inside) > len(now.inside):
            return False
        if edge == "start":
            return new.start_ok and (new.end_ok or not now.end_ok)
        return new.end_ok and (new.start_ok or not now.start_ok)

    if not now.start_ok:
        if now.stray_start:
            t = now.t_start if now.t_start is not None and now.t_start > start else start + 130 * len(now.stray_start)
            lo, hi = start + 20, int(t) + 160
        elif now.t_start is not None and now.t_start < start:  # where the words around say it starts
            lo, hi = max(0, int(now.t_start) - 200), min(start - 20, int(now.t_start) + 60)
        else:
            lo, hi = max(0, start - 700), start - 40
        for a in dips(level(lo, hi), lo, lo, hi, most=3):
            if good(new := listen(a, end), "start"):
                start, now = a, new
                break
    if not now.end_ok:
        if now.stray_end:
            t = now.t_end if now.t_end is not None and now.t_end < end else end - 130 * len(now.stray_end)
            lo, hi = int(t) - 100, end - 20
        elif now.t_end is not None and now.t_end > end:
            lo, hi = max(end + 20, int(now.t_end) - 40), int(now.t_end) + 250
        else:
            lo, hi = end + 40, end + 700
        for b in dips(level(lo, hi), lo, lo, hi, most=3):
            if good(new := listen(start, b), "end"):
                end, now = b, new
                break
    status = "bad" if not now.ok else "ok" if (start, end) == was else "fixed"
    return {"start": start, "end": end, "status": status, "note": now.note(), "heard": now.heard}
