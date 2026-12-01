"""旁白打磨 (a task of 脚本生成): the picked quotes as one narration, before anything is built on them.

Picking looks for good lines; this listens to how they run. Every quote must start and end where a thought
starts and ends (2026-11-30 review: sentences cut in half, chat and size advice between selling points), the
order must lead somewhere, and the opening must earn the next seconds. It can only move a quote's edges within
the lines around it, drop a quote, or change the order: the words stay the anchor's. It also proposes the words
on screen over the opening. Every video used to open with 「绿色毛呢大衣穿搭」; now each gets its own line, in a
style the last videos didn't use. Code keeps only titles that state nothing unverified.
"""
import re

from pydantic import BaseModel, Field

from ..contracts import Product, QuoteList
from .base import Agent

MAX_TITLE = 14
AROUND = 4  # clauses shown before and after each quote
WEAK_SPAN = 2
WEAK_HOOK = 3  # a score this low is worth picking again


class Context(BaseModel):
    i: int
    text: str
    picked: bool
    pause_after_ms: int = 0
    can_start: bool = True  # she stops right before it / after it: only there can the sound be cut
    can_end: bool = True
    ms: int = 0


class QuoteContext(BaseModel):
    seq: int
    role: str
    point: str
    lines: list[Context]


class PolishInput(BaseModel):
    product: Product
    quotes: list[QuoteContext]
    target_ms: tuple[int, int]
    claim_terms: list[str] = []
    banned_words: list[str] = []
    banned_word_exceptions: list[str] = []
    order_talk: list[str] = []
    max_opening_ms: int = 6500
    max_quote_ms: int = 12000
    chat_phrases: list[str] = []
    forbidden: list[str] = []  # hesitations, complaints, unverified materials
    risky: dict[int, str] = {}  # clause → why the review would send it back
    opening_connectives: list[str] = []


class Span(BaseModel):
    seq: int
    keep: bool = True
    first: int
    last: int
    strength: int = Field(default=4, ge=1, le=5)  # how much it makes one want the product
    why: str = ""


class PolishAnswer(BaseModel):
    """Where each quote really starts and ends, the order and how strong the opening is."""

    spans: list[Span] = Field(min_length=1)
    order: list[int] = Field(min_length=1)
    hook_score: int = Field(ge=1, le=5)
    hook_problem: str = ""


def said_text(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?；;：:“”\"'…~～]", "", text)


class PolishAgent(Agent[PolishInput, PolishAnswer]):
    name = "polish"
    title = "脚本生成（旁白打磨和开场钩子）"
    prompt_id = "polish"
    input_model = PolishInput
    output_model = PolishAnswer
    tier = "reasoning"
    max_attempts = 2

    # 2026-12-01: asked again in 8 of 8 runs, fixed in none (there is nothing better to start on)
    MINOR = ("以连接词",)

    def worth_a_retry(self, warnings):
        return [w for w in warnings if not any(m in w for m in self.MINOR)]

    def check(self, inp, out):
        shown = {q.seq: [c.i for c in q.lines] for q in inp.quotes}
        problems, used = [], set()
        if sorted(s.seq for s in out.spans) != sorted(shown):
            return [f"每段都要给出结果：{sorted(shown)}"]
        for s in out.spans:
            if not s.keep:
                continue
            ids = list(range(s.first, s.last + 1))
            if not ids or any(i not in shown[s.seq] for i in ids):
                problems.append(f"第 {s.seq} 段：first/last 必须是这段列出的句子编号，且 first ≤ last")
            elif used & set(ids):
                problems.append(f"第 {s.seq} 段和别的段重叠")
            used |= set(ids)
        kept = {s.seq for s in out.spans if s.keep}
        if set(out.order) != kept or len(out.order) != len(kept):
            problems.append(f"order 必须正好是保留的段：{sorted(kept)}")
        return problems

    def quality(self, inp, out):
        by_i = {c.i: c.text for q in inp.quotes for c in q.lines}
        ms = {c.i: c.ms + min(c.pause_after_ms, 300) for q in inp.quotes for c in q.lines}
        problems = []
        at = {c.i: c for q in inp.quotes for c in q.lines}
        for s in out.spans:
            if s.keep and not at[s.first].can_start:
                ok = [c.i for q in inp.quotes if q.seq == s.seq for c in q.lines if c.can_start]
                problems.append(f"第 {s.seq} 段从 {s.first} 开始会切在字上（她没有停顿）：first 只能是 {ok}，或 keep=false")
            if s.keep and not at[s.last].can_end:
                ok = [c.i for q in inp.quotes if q.seq == s.seq for c in q.lines if c.can_end]
                problems.append(f"第 {s.seq} 段到 {s.last} 结束会切在字上（她没有停顿）：last 只能是 {ok}，或 keep=false")
            length = sum(ms[i] for i in range(s.first, s.last + 1)) if s.keep else 0
            if s.keep and s.seq == out.order[0] and length > inp.max_opening_ms:
                problems.append(f"开场（第 {s.seq} 段）长达 {length / 1000:.1f} 秒，最多 {inp.max_opening_ms / 1000:.1f} 秒："
                                "只留最抓人的那一两句，或换更短的一段开场")
            elif length > inp.max_quote_ms:
                problems.append(f"第 {s.seq} 段 {length / 1000:.1f} 秒，最多 {inp.max_quote_ms / 1000:.0f} 秒")
            text = "".join(by_i[i] for i in range(s.first, s.last + 1)) if s.keep else ""
            if s.keep and (bad := [i for i in range(s.first, s.last + 1) if i in inp.risky]):
                problems.append(f"第 {s.seq} 段的 {bad} 会被审核打回（{inp.risky[bad[0]]}）：缩到不含它")
            if s.keep and vague_color(text, inp.product) and any(
                    names_color("".join(by_i[i] for i in range(x.first, x.last + 1)), inp.product)
                    for x in out.spans if x.keep and x.seq != s.seq):
                problems.append(f"第 {s.seq} 段的“这个颜色”没说是哪个颜色，别的段说的是另一个：keep=false")
            if s.keep and s.seq != out.order[0] and any(text.startswith(c) for c in inp.opening_connectives):
                problems.append(f"第 {s.seq} 段以连接词「{text[:2]}」开头，接不上前一段：往前补到句子开头，或换顺序")
        return problems


def names_color(text: str, product: Product) -> bool:
    return any(c.rstrip("色") in text for c in product.colors)


def vague_color(text: str, product: Product) -> bool:
    """「就这个颜色它主打的是那种大地色系」 of a product in four colours: which one, the viewer can't tell."""
    return (len(product.colors) > 1 and any(w in text for w in ("这个颜色", "这个色", "色系", "这种颜色"))
            and not names_color(text, product))


def unfit(inp: PolishInput, span: Span) -> bool:
    """A stretch whose sound can't be cut."""
    at = {c.i: c for q in inp.quotes for c in q.lines}
    return not at[span.first].can_start or not at[span.last].can_end


def polished(inp: PolishInput, out: PolishAnswer, quotes: QuoteList, clauses: dict) -> QuoteList | None:
    """The quotes with their new edges and order; None when that leaves too little (the pick stands then)."""
    spans = {s.seq: s for s in out.spans}
    by_seq = {q.seq: q for q in quotes.quotes}
    made = []
    length = {s.seq: clauses[s.last].end_ms - clauses[s.first].start_ms for s in out.spans if s.keep}
    order = list(out.order)
    for seq in [q for q in order if unfit(inp, spans[q])]:  # the model was told twice: without them, when enough is left
        if len(order) > 2 and sum(length[q] for q in order if q != seq) >= inp.target_ms[0] * 0.75:
            order.remove(seq)
    for seq in sorted(order, key=lambda q: spans[q].strength):  # the weak ones go while enough is left
        if spans[seq].strength <= WEAK_SPAN and len(order) > 2 and seq != order[0] and (
                sum(length[q] for q in order if q != seq) >= inp.target_ms[0] * 0.75):
            order.remove(seq)
    for n, seq in enumerate(order):
        s, q = spans[seq], by_seq[seq]
        ids = list(range(s.first, s.last + 1))
        role = "opening" if n == 0 else "ending" if n == len(order) - 1 else "middle"
        made.append(q.model_copy(update={"seq": n + 1, "line_ids": ids, "role": role,
                                         "text": "".join(clauses[i].text for i in ids)}))
    total = sum(clauses[q.line_ids[-1]].end_ms - clauses[q.line_ids[0]].start_ms for q in made)
    before = sum(clauses[q.line_ids[-1]].end_ms - clauses[q.line_ids[0]].start_ms for q in quotes.quotes)
    lo, hi = inp.target_ms
    if len(made) < 2 or total < before * 0.3 or total > hi * 1.15:  # short is fine: the length check decides
        return None
    return quotes.model_copy(update={"quotes": made, "polished": True})
