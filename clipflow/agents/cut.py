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


class CutInput(BaseModel):
    product: Product
    seconds: tuple[float, float]
    phrases: list[Phrase]
    refused: list[str] = []


class Piece(BaseModel):
    first: int
    last: int
    fact: str = ""


class CutAnswer(BaseModel):
    """The pieces of the passage that stay, in the order they are played."""

    cuts: list[Piece] = Field(min_length=3)


def phrase_line(p: Phrase) -> str:
    return f"{p.i}\t{p.s:.1f}s\t{'‖' if p.start else '·'}\t{'‖' if p.end else '·'}\t{p.text}"


class CutAgent(Agent[CutInput, CutAnswer]):
    name = "cut"
    title = "剪辑"
    prompt_id = "cut"
    input_model = CutInput
    output_model = CutAnswer
    tier = "reasoning"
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
            used |= set(ids)
            total += sum(at[i].s for i in ids)
        lo, hi = inp.seconds
        if not problems and not lo <= total <= hi:
            problems.append(f"总共 {total:.1f} 秒，要求 {lo:.0f}–{hi:.0f} 秒：{'再剪紧一点' if total > hi else '再留几个有用的短语'}")
        return problems
