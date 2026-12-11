"""剪辑 (a task of 脚本生成): one short passage of the stream → the cut list of a narration.

Learned from 15 published videos, three of which were cut from replays we have (docs/EDIT_STUDY.md): an editor takes
30-85 s of talk, cuts inside the sentences down to one fact per phrase, drops everything else, and puts the strongest
line first. The passage comes in phrases, split wherever she really stops, so that any of them can be cut out cleanly.
"""
from pydantic import BaseModel, Field

from ..contracts import Product
from .base import Agent


class Phrase(BaseModel):
    i: int
    text: str
    s: float
    start: bool = True
    end: bool = True


class Ending(BaseModel):
    """A whole sentence from elsewhere in the same replay that the narration may close on."""

    n: int
    text: str
    s: float


class CutInput(BaseModel):
    product: Product
    seconds: tuple[float, float]
    phrases: list[Phrase]
    refused: list[str] = []
    endings: list[Ending] = []
    # words a piece may not end on (calls to the live room, chat) and the first piece may not start with (fillers,
    # connectives that lean on what came before): from config (rules), checked by code
    not_at_end: list[str] = []
    not_at_start: list[str] = []


class Piece(BaseModel):
    first: int
    last: int
    fact: str = ""


class CutAnswer(BaseModel):
    """The pieces of the passage that stay, in the order they are played."""

    cuts: list[Piece] = Field(min_length=3)
    ending: int = 0  # n of one of `endings` to close on after the cuts; 0 = the last cut is the ending


def phrase_line(p: Phrase) -> str:
    return f"{p.i}\t{p.s:.1f}s\t{'‖' if p.start else '·'}\t{'‖' if p.end else '·'}\t{p.text}"


ENDING_S = 5.0  # at her own pace: about 4 s in the finished video, the longest published ending
MAX_PIECES = 8  # the editors' videos are one stretch with a few digressions left out; every cut can clip a word


class CutAgent(Agent[CutInput, CutAnswer]):
    name = "cut"
    title = "剪辑"
    prompt_id = "cut"
    input_model = CutInput
    output_model = CutAnswer
    tier = "pick"
    max_attempts = 3

    def check(self, inp, out):
        at = {p.i: p for p in inp.phrases}
        problems, used, total = [], set(), 0.0
        for k, c in enumerate(out.cuts, 1):
            ids = list(range(c.first, c.last + 1))
            if not ids or any(i not in at for i in ids):
                problems.append(f"第 {k} 段：{c.first}–{c.last} 不是列表里连续的编号")
                continue
            if not at[c.first].start:
                problems.append(f"第 {k} 段不能从 {c.first} 开始（前面没有停顿）：往前找 start=true 的，或换一段")
            if not at[c.last].end:
                problems.append(f"第 {k} 段不能到 {c.last} 结束（后面没有停顿）：往后找 end=true 的，或换一段")
            if used & set(ids):
                problems.append(f"第 {k} 段和前面的重叠")
            elif used and c.first < max(used):  # her order (2026-12-02: reordered phrases didn't hang together)
                problems.append(f"第 {k} 段在前一段之前：照她说的顺序，编号从小到大")
            used |= set(ids)
        if out.ending and out.ending not in {e.n for e in inp.endings}:
            problems.append(f"ending={out.ending} 不在 endings 里：填 endings 的 n，或 0")
        return problems

    def quality(self, inp, answer):
        """The length is worth asking again for, but a clean cut a little short beats none: with the places that can't
        be cut cleanly taken out, a passage may not have enough left (2026-12-02: three products refused for it)."""
        at = {p.i: p for p in inp.phrases}
        chosen = next((e for e in inp.endings if e.n == answer.ending), None)
        total = sum(at[i].s for c in answer.cuts for i in range(c.first, c.last + 1)) + (chosen.s if chosen else 0)
        lo, hi = inp.seconds
        out = []
        if not lo <= total <= hi:
            out.append(f"总共 {total:.1f} 秒，要求 {lo:.0f}–{hi:.0f} 秒：{'再剪紧一点' if total > hi else '再留几个有用的短语'}")
        if chosen and chosen.s > ENDING_S:  # a line from elsewhere closes in one short sentence (docs/EDIT_STUDY.md 六)
            out.append(f"结尾那句 {chosen.s:.1f} 秒，要在 {ENDING_S:.0f} 秒以内：换一句短的，或用这一段自己的收尾")
        if len(answer.cuts) > MAX_PIECES:
            out.append(f"剪成了 {len(answer.cuts)} 段，最多 {MAX_PIECES} 段：整句整句地留，只删跑题的整句")
        out += [f"第 {k} 段停在「{at[c.last].text}」：{why}，停在它前面一句（end=true 的）"
                for k, c in enumerate(answer.cuts, 1) if c.last in at and (why := dangling_end(at[c.last].text, inp.not_at_end))]
        first = at.get(answer.cuts[0].first)
        if first and (word := next((w for w in inp.not_at_start if _bare(first.text).startswith(w)), None)):
            out.append(f"第 1 段从「{first.text}」开始，开头是「{word}」：从一句单独听得懂、直接说商品的话开始")
        return out


ANSWERS = ("对呀", "对吧", "对不对", "是吧", "是不是", "好不好", "是的", "对", "好吧", "对的", "对啊", "是啊", "可以的", "嗯")
# 对的: 「…是不是也很好看的，对的」 left half a 对的 at a cut and a stray 对 on the next line (人间晚秋, 2026-12-07)
LINKERS = ("而且", "然后", "但是", "所以", "因为", "还有")  # a line stopping on one stops mid-thought: 「…很好看哦，对，
# 而且」 closed a line of 人间晚秋 (2026-12-08, the final listening check refused it)


def _bare(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def dangling_end(text: str, calls: list[str]) -> str:
    """Why a piece can't end on this phrase, or "": a bare answer word left hanging (「…就走了就走了对」), or a call to
    the live room (「来准备好打底衫所有女生人手一件」): the narration then stops on talk to the room, not on the product
    (2026-12-03, both flagged by the review after the cut)."""
    bare = _bare(text)
    if bare.endswith(ANSWERS):
        return "结尾是应声词"
    if bare.endswith(LINKERS):
        return "结尾是没说完的连接词"
    if word := next((w for w in calls if w and w in bare), None):
        return f"是对直播间说的话（{word}）"
    return ""
