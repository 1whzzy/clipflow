"""字幕校对 (a task of 脚本生成): the anchor's words as on-screen captions, with the speech recognizer's
mistakes fixed. Whisper hears 韩版 as 「寒版」 and 减龄 as 「减零」 (2026-11-28 review): the audio is
right, the caption is what looks wrong.

The model only proposes corrections; code keeps one only if it is a correction and not a rewrite:
the same number of characters (punctuation aside) and at most a few characters changed. Anything
else falls back to the anchor's words as transcribed. The spoken line is never changed.
"""
import re

from pydantic import BaseModel

from ..contracts import Product
from ..words import one_word
from .base import Agent

PUNCT = r"[\s，。！？、,.!?；;：:“”\"'…~～]"


class CaptionLine(BaseModel):
    seq: int
    text: str


class CaptionInput(BaseModel):
    product: Product
    lines: list[CaptionLine]
    known_fixes: dict[str, str] = {}  # wrong → right, from config (caption_fixes)
    max_chars: int = 16  # one on-screen caption at most (rules.caption_cue_chars)


class FixedLine(BaseModel):
    seq: int
    # the line with recognition errors fixed, in on-screen pieces broken where a viewer would pause:
    # the transcript often has no punctuation, and an even split cut words in half (「…长度很 / 大它是…」,
    # 2026-11-28). Only the pieces are asked for: writing the caption out a second time made this the
    # slowest call of its step.
    cues: list[str] = []
    caption: str = ""  # filled in by code: the pieces joined, or the line as transcribed


class CaptionAnswer(BaseModel):
    lines: list[FixedLine]


def _bare(text: str) -> str:
    return re.sub(PUNCT, "", text)


def changed_chars(before: str, after: str) -> int | None:
    """Characters changed by a correction, or None when it isn't one (a different length: a rewrite)."""
    a, b = _bare(before), _bare(after)
    if len(a) != len(b):
        return None
    return sum(x != y for x, y in zip(a, b, strict=True))


def max_changes(text: str) -> int:
    """Recognition errors come one or two characters at a time; more than this is a rewrite."""
    return max(2, len(_bare(text)) // 6)


class CaptionAgent(Agent[CaptionInput, CaptionAnswer]):
    name = "captions"
    title = "字幕校对"
    prompt_id = "captions"
    input_model = CaptionInput
    output_model = CaptionAnswer
    tier = "check"
    max_attempts = 3

    def quality(self, inp, out):
        """A line without usable breaks is asked for again: pictures and captions both change at them."""
        text = {x.seq: x.text for x in inp.lines}
        problems = []
        for x in out.lines:
            if x.seq not in text:  # a line that was never asked about (architect's review F-01, 2026-12-05): ask again
                problems.append(f"第 {x.seq} 句不在这次要校对的 {len(text)} 行里：只回答给到的行，序号照原样")
                continue
            if not x.cues and len(_bare(text[x.seq])) > inp.max_chars:
                problems.append(f"第 {x.seq} 句没有可用的分段：各段连起来必须和原句字数一样，每段不超过 {inp.max_chars} 个字")
            for a, b in zip(x.cues, x.cues[1:]):
                if splits_phrase(a, b):
                    problems.append(f"第 {x.seq} 句「{a} / {b}」把词组拆开了，换个地方断")
        return problems

    def repair(self, inp, out):
        """Keep the corrections that are corrections; every other line as transcribed, without pieces."""
        given = {x.seq: x.cues for x in out.lines}
        lines = []
        for x in inp.lines:
            cues = mend([c for c in given.get(x.seq, []) if _bare(c)], inp.max_chars)
            after = "".join(given.get(x.seq, [])) if cues else x.text
            n = changed_chars(x.text, after)
            if n is None or n > max_changes(x.text):  # a rewrite, not a correction
                lines.append(FixedLine(seq=x.seq, caption=x.text))
                continue
            caption = x.text if n == 0 else after  # unchanged: keep the transcript's punctuation
            lines.append(FixedLine(seq=x.seq, caption=caption, cues=cues if fits(cues, caption, inp.max_chars + 1) else []))
        return CaptionAnswer(lines=lines)


# A caption may not end on these (what follows belongs to them) or start with these (they belong to what
# came before). 2026-11-30 review: 「你就可以去配一个那 / 种滑雪一点的包包」.
OPEN_ENDS = ("那种", "这种", "一种", "非常", "特别", "超级", "比较", "稍微", "属于", "因为", "所以", "然后", "但是", "如果",
             "而且", "就是", "或者", "还是", "包括", "一个", "一点点", "有一点", "有点", "非常的", "特别的", "超级的", "比较的",
             "不是", "是那", "去配", "可以去")
OPEN_CHARS = "那这哪很最更太把被给跟和与在从为将让叫使比所如因但而并且才又正不没每各"
WHOLE = ("暖和", "柔和", "温和", "缓和", "高跟", "平跟", "粗跟", "细跟", "反正", "认为")  # end like the above but are complete
NEW_CLAUSE = ("所以", "但是", "然后", "因为", "而且", "如果", "不过")
COMPLETE_ENDS = ("一点点", "有一点", "有点", "一个", "那种", "这种")
SHORT_OPEN = "是还你我它他她也又就会能要去来有在那这"
CLOSED_STARTS = "的了吗呢吧啊呀们种些"


def splits_phrase(a: str, b: str) -> bool:
    a, b = _bare(a), _bare(b)
    if b.startswith(NEW_CLAUSE) and a.endswith(COMPLETE_ENDS):  # 「又加了一点点 / 所以你穿起来…」: two clauses
        return False
    if not a or not b:
        return False
    if one_word(a, b):
        return True
    if len(a) <= 3 and a[-1] in SHORT_OPEN:  # 「它还 / 不是那种…」「它是 / 那种很像…」「然后你 / 下面…」
        return True
    return (a[-1] in OPEN_CHARS and not a.endswith(WHOLE)) or a.endswith(OPEN_ENDS) or (
        b[0] in CLOSED_STARTS or b.startswith("一点的"))


def bad_breaks(cues: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for a, b in zip(cues, cues[1:]) if splits_phrase(a, b)]


def break_again(cues: list[str], max_chars: int) -> list[str]:
    """The same characters in pieces without a bad break, as near the given pieces as possible; the given ones
    when there is no better way."""
    text = "".join(_bare(c) for c in cues)
    given, n = set(), 0
    for c in cues:
        n += len(_bare(c))
        given.add(n)
    size = len(text)
    best: list[tuple[float, int]] = [(0.0, 0)] + [(float("inf"), 0)] * size
    for j in range(1, size + 1):
        for i in range(max(0, j - max_chars - 1), j):
            k = j - i
            cost = best[i][0] + (k - 7) ** 2 / 8 + (6 if k < 3 else 0) + (4 if k > max_chars else 0)
            if j < size:
                cost += 0 if j in given else 5
                cost += 200 if splits_phrase(text[i:j], text[j:]) else 0
            if cost < best[j][0]:
                best[j] = (cost, i)
    out, j = [], size
    while j > 0:
        i = best[j][1]
        out.append(text[i:j])
        j = i
    out = out[::-1]
    return out if len(bad_breaks(out)) < len(bad_breaks(cues)) else cues


def mend(cues: list[str], max_chars: int) -> list[str]:
    """The same words with bad breaks moved: an open ending goes to the next piece, a closed start to the
    one before, and two clauses in one piece come apart at their comma. Breaks that can't be moved within
    max_chars + 1 stay."""
    pieces: list[str] = []
    for c in cues:
        parts = [p for p in re.split(r"[，,。！？!?；;]", c) if _bare(p)]
        if len(parts) > 1 and all(len(_bare(p)) >= 3 for p in parts):
            pieces += parts
        elif _bare(c):
            pieces.append(c.strip("，,。 "))
    for _ in range(3):
        for k in range(len(pieces) - 1):
            a, b = pieces[k], pieces[k + 1]
            if not splits_phrase(a, b):
                continue
            if len(_bare(a + b)) <= max_chars:
                pieces[k:k + 2] = [a + b]
                break
            tail = next((w for w in sorted(OPEN_ENDS, key=len, reverse=True) if a.endswith(w)), None) or (
                a[-1] if a[-1] in OPEN_CHARS else None)
            if tail and len(_bare(a)) - len(tail) >= 2 and len(_bare(b)) + len(tail) <= max_chars + 1:
                pieces[k], pieces[k + 1] = a[:-len(tail)], tail + b
            elif b[0] in CLOSED_STARTS and len(_bare(b)) >= 3 and len(_bare(a)) < max_chars + 1:
                pieces[k], pieces[k + 1] = a + b[0], b[1:]
    for _ in range(len(pieces)):  # what can't be moved: the pieces around it are broken again, the others stay
        k = next((k for k in range(len(pieces) - 1) if splits_phrase(pieces[k], pieces[k + 1])), None)
        if k is None:
            break
        for lo, hi in ((k, k + 2), (k, k + 3), (k - 1, k + 2), (k - 1, k + 3), (0, len(pieces))):
            lo, hi = max(0, lo), min(len(pieces), hi)
            tried = pieces[:lo] + break_again(pieces[lo:hi], max_chars) + pieces[hi:]
            if len(bad_breaks(tried)) < len(bad_breaks(pieces)):
                pieces = tried
                break
        else:
            break
    return pieces


def fits(cues: list[str], caption: str, max_chars: int) -> bool:
    """Pieces that are exactly the caption (punctuation aside), each short enough for the screen."""
    return bool(cues) and _bare("".join(cues)) == _bare(caption) and all(0 < len(_bare(c)) <= max_chars
                                                                         for c in cues)


class Proofread(BaseModel):
    """{spoken line: caption} for the lines whose caption was corrected; {caption: on-screen pieces}."""

    captions: dict[str, str]
    cues: dict[str, list[str]] = {}
    halves: dict[str, str] = {}  # {spoken line: what it breaks off} for lines that start or end half-way (断句审核)


def proofread(inp: CaptionInput, out: CaptionAnswer) -> Proofread:
    text = {x.seq: x.text for x in inp.lines}
    return Proofread(captions={text[x.seq]: x.caption for x in out.lines if x.caption != text[x.seq]},
                     cues={x.caption: x.cues for x in out.lines if len(x.cues) > 1})
