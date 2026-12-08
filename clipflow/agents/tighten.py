"""精剪 Agent: which runs of her sentences an editor would take out of the middle. The editors' cuts are one brisk pitch
(the point, why, the fabric, a detail, how to wear it); a stretch of her livestream talk wanders — an argument with the
room (「你可以要求卫衣要做厚…这么厚干嘛呀」, 亦安时予, 2026-12-08), a point said twice, step-by-step how-to. One call a
video; code takes a run out only where she pauses around it and what follows still follows."""
from pydantic import BaseModel

from ..contracts import Product
from .base import Agent


class TightLine(BaseModel):
    seq: int
    text: str
    secs: float


class TightenInput(BaseModel):
    product: Product
    lines: list[TightLine]  # the whole narration, sentence by sentence, in order
    most_secs: float  # of the narration, at most, that may be taken out in all


class Cut(BaseModel):
    first: int  # seq of the first sentence taken out
    last: int  # seq of the last (inclusive)
    why: str = ""


class TightenAnswer(BaseModel):
    """The runs to take out, most worth cutting first; none when it is already tight."""

    cuts: list[Cut] = []


MAX_CUTS = 3


class TightenAgent(Agent[TightenInput, TightenAnswer]):
    name = "tighten"
    title = "精剪"
    prompt_id = "tighten"
    input_model = TightenInput
    output_model = TightenAnswer
    tier = "check"
    max_attempts = 2

    def check(self, inp, out):
        seqs = [x.seq for x in inp.lines]
        problems = []
        if len(out.cuts) > MAX_CUTS:
            problems.append(f"最多 {MAX_CUTS} 段")
        for c in out.cuts:
            if c.first not in seqs or c.last not in seqs or c.first > c.last:
                problems.append(f"{c.first}–{c.last} 不是有效的句子范围")
            elif c.first == seqs[0] or c.last == seqs[-1]:
                problems.append(f"{c.first}–{c.last}：第一句和最后一句不能删")
        return problems
