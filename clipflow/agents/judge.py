"""旁白总编 and 旁白终审 (tasks of 脚本生成): meaning is judged by a model, facts by code.

Word lists for chat, stutter and stray endings kept missing the next case (「对的」, 「宝贝们」, 2026-12-01), and a list
can't decide what to do instead: 「…很好看的对的」 is said in one go, so the only edit is to end on another line.
The editor gets several complete narrations as a viewer would hear them, with where the sound can be cut, against
narrations the shop published, and gives the final edit. The reviewer then reads the final text once, knowing nothing
else. Code checks what it can know for certain: the lines exist, every cut lies in a real pause, nothing overlaps.
"""
from typing import Literal

from pydantic import BaseModel, Field

from ..contracts import Product
from .base import Agent

Score = Field(ge=1, le=5)


class Clause(BaseModel):
    i: int
    text: str
    s: float  # seconds
    start: bool  # she stops right before it: a line may start here
    end: bool  # and right after it: a line may end here


class VersionLine(BaseModel):
    seq: int
    clauses: list[Clause]
    picture: bool = True  # the picture is clear from its start on: it may open the video

    @property
    def text(self) -> str:
        return "".join(c.text for c in self.clauses)


class Version(BaseModel):
    n: int
    lines: list[VersionLine]


class JudgeInput(BaseModel):
    product: Product
    versions: list[Version]
    openings: list[VersionLine] = []  # other lines of the replay that could open it
    seconds: tuple[float, float] = (20, 34)
    refused: list[str] = []  # lines the final review refused: not again


class VersionScore(BaseModel):
    n: int
    hook: int = Score
    clear: int = Score
    flow: int = Score
    sell: int = Score
    ending: int = Score


class Cut(BaseModel):
    """A line of the final edit: which line it comes from and which of its clauses, first to last."""

    source: Literal["version", "opening"] = "version"
    seq: int
    first: int
    last: int


class JudgeAnswer(BaseModel):
    """The scores of every version as given, the best one, and the final edit made from it."""

    scores: list[VersionScore] = Field(min_length=1)
    best: int
    edit: list[Cut] = Field(min_length=2)
    reason: str = ""


class JudgeAgent(Agent[JudgeInput, JudgeAnswer]):
    name = "judge"
    title = "旁白总编"
    prompt_id = "judge"
    input_model = JudgeInput
    output_model = JudgeAnswer
    tier = "pick"
    max_attempts = 3

    def messages(self, inp):
        return super().messages(inp)

    def check(self, inp, out):
        known = {v.n: v for v in inp.versions}
        if out.best not in known:
            return [f"best 必须是 {sorted(known)} 之一"]
        pools = {"version": {x.seq: x for v in inp.versions if v.n == out.best for x in v.lines},
                 "opening": {x.seq: x for x in inp.openings}}
        problems, used, total = [], set(), 0.0
        for k, c in enumerate(out.edit, 1):
            line = pools[c.source].get(c.seq)
            if line is None:
                problems.append(f"第 {k} 句：{c.source} 里没有 seq {c.seq}")
                continue
            at = {x.i: x for x in line.clauses}
            if c.first not in at or c.last not in at or c.first > c.last:
                problems.append(f"第 {k} 句：first/last 必须是这句的小句编号 {sorted(at)}，且 first ≤ last")
                continue
            if not at[c.first].start:
                problems.append(f"第 {k} 句从 {c.first} 开始会切在字上：只能从 {[i for i, x in at.items() if x.start]} 开始")
            if not at[c.last].end:
                problems.append(f"第 {k} 句到 {c.last} 结束会切在字上：只能在 {[i for i, x in at.items() if x.end]} 结束")
            ids = set(range(c.first, c.last + 1))
            said = "".join(at[i].text for i in sorted(ids) if i in at)
            if r := next((r for r in inp.refused if r.partition("：")[0] and r.partition("：")[0] in said), None):
                problems.append(f"第 {k} 句是终审否掉的（{r}）：换一句")
            if ids & used:
                problems.append(f"第 {k} 句和前面的句子重叠")
            used |= ids
            total += sum(at[i].s for i in ids if i in at)
            if c.source == "opening" and k > 1:
                problems.append("openings 里的句子只能放第一句")
        lo, hi = inp.seconds
        if not problems and not lo <= total <= hi:
            problems.append(f"全片 {total:.1f} 秒，要求 {lo:.0f}–{hi:.0f} 秒：{'删掉最弱的' if total > hi else '少删一些，或换一版'}")
        return problems


class FinalLine(BaseModel):
    seq: int
    text: str


class ReviewInput(BaseModel):
    product: Product
    lines: list[FinalLine]


class ReviewedLine(BaseModel):
    seq: int
    ok: bool
    kind: Literal["none", "chat", "order", "unclear", "stutter", "half", "off_topic", "negative", "ending",
                  "jump", "hook"] = "none"  # jump: doesn't follow from the line before (v4); hook: a weak first line (v5)
    why: str = ""


class ReviewAnswer(BaseModel):
    """For every line of the final narration: may it stay?"""

    lines: list[ReviewedLine]


class ReviewAgent(Agent[ReviewInput, ReviewAnswer]):
    name = "review_narration"
    title = "旁白终审"
    prompt_id = "review_narration"
    input_model = ReviewInput
    output_model = ReviewAnswer
    tier = "check"
    max_attempts = 2

    def check(self, inp, out):
        missing = {x.seq for x in inp.lines} ^ {x.seq for x in out.lines}
        return [f"每句都要有结果，多或少了 {sorted(missing)}"] if missing else []
