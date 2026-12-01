"""断句审核 (a task of 脚本生成): a second reader of where a narration is cut and where its captions break.

Code knows which characters are one word (clipflow/words.py); it doesn't know that 「就颜色 / 很特别这是我们…」 is
no way to say a sentence. This reader does. It may only move caption breaks (code keeps its answer when the words
are exactly the same and no break is worse), and say that a line starts or ends half-way.
"""
from pydantic import BaseModel

from .base import Agent
from .captions import _bare, bad_breaks, fits


class BreakLine(BaseModel):
    seq: int
    text: str
    before: str = ""  # said right before it in the replay, and right after it: not in the video
    after: str = ""
    cues: list[str] = []


class BreaksInput(BaseModel):
    lines: list[BreakLine]
    max_chars: int = 12


class JudgedLine(BaseModel):
    seq: int
    start_ok: bool = True
    end_ok: bool = True
    problem: str = ""
    cues: list[str] = []


class BreaksAnswer(BaseModel):
    """Every line: whether it starts and ends at a whole word and thought, and its caption pieces."""

    lines: list[JudgedLine]


class BreaksAgent(Agent[BreaksInput, BreaksAnswer]):
    name = "breaks"
    title = "断句审核"
    prompt_id = "breaks"
    input_model = BreaksInput
    output_model = BreaksAnswer
    tier = "reasoning"
    max_attempts = 2

    def check(self, inp, out):
        missing = {x.seq for x in inp.lines} - {x.seq for x in out.lines}
        return [f"缺少第 {sorted(missing)} 句"] if missing else []

    def repair(self, inp, out):
        given = {x.seq: x for x in inp.lines}
        lines = []
        for x in out.lines:
            if x.seq not in given:
                continue
            old = given[x.seq].cues
            whole = "".join(old)
            same = old and _bare("".join(x.cues)) == _bare(whole) and fits(x.cues, whole, inp.max_chars + 1)
            cues = x.cues if same and len(bad_breaks(x.cues)) <= len(bad_breaks(old)) else old
            lines.append(x.model_copy(update={"cues": cues}))
        return BreaksAnswer(lines=lines)
