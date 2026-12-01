"""开场标题 (a task of 脚本生成): words on screen over the opening, or none.

They used to come with the polish, before the editor had decided what the video says: some had little to do with it,
some were no reason to keep watching (「冬天套上派克之前」, 2026-12-01 review). Now one model writes several from the
final narration, each on one line of it, and another, who sees only the finished words, scores them as a viewer.
Only a title that is a strong hook, on a real selling point and borne out by the video is used; otherwise there is
none. Code checks facts: length, prices, banned and unverified words, and that the line it stands on is there.
"""
from typing import Literal

from pydantic import BaseModel, Field

from ..contracts import Product
from ..rules import PRICE, order_talk
from .base import Agent
from .polish import MAX_TITLE, said_text

Style = Literal["疑问", "痛点", "反差", "结果", "悬念", "场景", "数字", "人群", "对比", "原话"]
STRONG_IN_ALL = 14  # of 15 together
STRONG = 4  # of 5: below this, for hook, relation to the video or selling point, a title is left out


class TitleLine(BaseModel):
    seq: int
    text: str


class TitleInput(BaseModel):
    product: Product
    lines: list[TitleLine]
    recent: list[str] = []  # the last videos' titles, newest first: "style|text"
    banned_words: list[str] = []
    banned_word_exceptions: list[str] = []
    claim_terms: list[str] = []
    order_talk: list[str] = []


class TitleIdea(BaseModel):
    style: Style
    rows: list[str] = Field(min_length=1, max_length=2)  # as shown, one or two rows
    accent: str = ""  # the word to bring out; part of a row
    seq: int  # the line it stands on
    point: str  # the selling point it brings out

    @property
    def text(self) -> str:
        return "，".join(self.rows)


class TitleAnswer(BaseModel):
    """Title ideas in different styles; empty when the narration has nothing that makes a hook."""

    titles: list[TitleIdea] = []


def fact_problems(t: TitleIdea, inp: TitleInput) -> list[str]:
    text, out = "".join(t.rows), []
    if not 4 <= len(said_text(text)) <= MAX_TITLE + 2 or any(len(said_text(r)) > 11 for r in t.rows):
        out.append(f"「{t.text}」要 4–{MAX_TITLE + 2} 个字，每行最多 11 个字")
    if t.seq not in {x.seq for x in inp.lines}:
        out.append(f"「{t.text}」的 seq {t.seq} 不存在")
    if PRICE.search(text) or "¥" in text or "￥" in text:
        out.append(f"「{t.text}」不能写价格")
    checked = text
    for ok in inp.banned_word_exceptions:
        checked = checked.replace(ok, "")
    if w := next((w for w in inp.banned_words if w in checked), None):
        out.append(f"「{t.text}」含极限词「{w}」")
    if w := next((w for w in inp.claim_terms if w in text and w not in inp.product.verified_claims), None):
        out.append(f"「{t.text}」的「{w}」未核实")
    if w := order_talk(text, inp.order_talk):
        out.append(f"「{t.text}」是尺码/下单话术「{w}」")
    if t.accent and not any(t.accent in r for r in t.rows):
        out.append(f"「{t.text}」的 accent「{t.accent}」不在标题里")
    return out


class TitleAgent(Agent[TitleInput, TitleAnswer]):
    name = "titles"
    title = "开场标题"
    prompt_id = "titles"
    input_model = TitleInput
    output_model = TitleAnswer
    tier = "creative"
    max_attempts = 2

    def repair(self, inp, out):
        return TitleAnswer(titles=[t for t in out.titles if not fact_problems(t, inp)])


class JudgedTitle(BaseModel):
    n: int
    hook: int = Field(ge=1, le=5)
    related: int = Field(ge=1, le=5)
    point: int = Field(ge=1, le=5)
    clear: bool
    true: bool

    @property
    def strong(self) -> bool:
        return self.clear and self.true and min(self.hook, self.related, self.point) >= STRONG and (
            self.hook + self.related + self.point >= STRONG_IN_ALL)


class NumberedTitle(BaseModel):
    n: int
    text: str


class TitleJudgeInput(BaseModel):
    product: Product
    lines: list[TitleLine]
    titles: list[NumberedTitle]


class TitleJudgeAnswer(BaseModel):
    """How each title does with a viewer, and the one to use; 0: none, the video is better without."""

    scores: list[JudgedTitle]
    best: int = 0


class TitleJudgeAgent(Agent[TitleJudgeInput, TitleJudgeAnswer]):
    name = "title_judge"
    title = "标题评审"
    prompt_id = "title_judge"
    input_model = TitleJudgeInput
    output_model = TitleJudgeAnswer
    tier = "reasoning"
    max_attempts = 2

    def check(self, inp, out):
        wrong = {t.n for t in inp.titles} ^ {s.n for s in out.scores}
        return [f"每个标题都要打分，多或少了 {sorted(wrong)}"] if wrong else []


def chosen(ideas: list[TitleIdea], verdict: TitleJudgeAnswer) -> TitleIdea | None:
    """The judge's choice when it is strong in everything; none otherwise."""
    strong = {s.n for s in verdict.scores if s.strong}
    return ideas[verdict.best - 1] if verdict.best in strong and 0 < verdict.best <= len(ideas) else None
