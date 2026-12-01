"""商品定位 Agent, second task: inside a confirmed selling stretch, join the anchor's clauses into
sentences and say which sentences are about THIS product.

A selling stretch still holds chat: greetings, "点关注", answers to the comments, a word about another
item. The knowledge base keeps only what the anchor says about the product, one sentence per row, each
tagged with what it talks about (面料, 版型, 价格优惠 …) so later steps can look sentences up by topic.

Why the model draws the sentence boundaries: live speech transcribed by Whisper has commas and almost
no full stops, so punctuation and pauses don't say where a sentence ends (on the 11.10 replay, every
"sentence" cut that way ran to the length cap). The model answers with clause numbers only; code
checks that every clause lands in exactly one sentence, in order, so nothing is dropped or invented.
"""
from typing import Literal

from pydantic import BaseModel, Field

from ..contracts import Product
from .base import Agent
from .locate import _clock

About = Literal["product", "other_item", "chat"]
Topic = Literal["开场引入", "痛点", "面料", "版型", "颜色", "尺码", "上身效果", "搭配场景", "做工细节", "价格优惠",
                "促单", "其他"]
TOPICS: tuple[str, ...] = Topic.__args__
MAX_CLAUSES = 8  # a longer "sentence" is a run-on the model should split
MAX_SENTENCE_MS = 20_000


class Clause(BaseModel):
    i: int
    start_ms: int
    end_ms: int
    text: str


class SentenceInput(BaseModel):
    product: Product
    clauses: list[Clause]


class FoundSentence(BaseModel):
    first: int = Field(description="first clause number")
    last: int = Field(description="last clause number (same as first for a one-clause sentence)")
    about: About = Field(description="product 在讲这件商品；other_item 在讲别的商品；chat 闲聊、互动、直播间话术")
    topic: Topic = Field(description="about=product 时这句主要讲什么；其余填 其他")
    complete: bool = Field(description="单独拿出来听得懂、是完整的一句话（不是半句、不依赖上一句）")


class SentenceAnswer(BaseModel):
    """The clauses grouped into sentences, in order, every clause in exactly one sentence."""

    sentences: list[FoundSentence]


def clause_text(c: Clause) -> str:
    return f"{c.i}\t[{_clock(c.start_ms)}-{_clock(c.end_ms)}]\t{c.text}"


class SentenceAgent(Agent[SentenceInput, SentenceAnswer]):
    name = "sentences"
    title = "逐句筛选"
    prompt_id = "sentences"
    input_model = SentenceInput
    output_model = SentenceAnswer
    tier = "fast"
    text_fields = {"clauses": clause_text}

    def repair(self, inp, out):
        # order by position; a topic on a sentence that isn't about the product means nothing: 其他
        fixed = [s if s.about == "product" else s.model_copy(update={"topic": "其他"})
                 for s in sorted(out.sentences, key=lambda s: s.first)]
        return out.model_copy(update={"sentences": fixed})

    def check(self, inp, out):
        ids = [c.i for c in inp.clauses]
        pos = {i: n for n, i in enumerate(ids)}
        problems, expect = [], 0
        for s in out.sentences:
            if s.first not in pos or s.last not in pos:
                problems.append(f"句子 {s.first}–{s.last}：分句编号不在输入里")
                continue
            if pos[s.last] < pos[s.first]:
                problems.append(f"句子 {s.first}–{s.last}：last 小于 first")
                continue
            if pos[s.first] > expect:
                problems.append(f"分句 {ids[expect]}–{ids[pos[s.first] - 1]} 没有归到任何句子里")
            elif pos[s.first] < expect:
                problems.append(f"句子 {s.first}–{s.last} 和前一句重叠")
            expect = max(expect, pos[s.last] + 1)
        if expect < len(ids):
            problems.append(f"最后的分句 {ids[expect]}–{ids[-1]} 没有归到任何句子里：每个分句都要归到一句里")
        return problems

    def quality(self, inp, out):
        by = {c.i: c for c in inp.clauses}
        pos = {c.i: n for n, c in enumerate(inp.clauses)}
        long = [s for s in out.sentences
                if pos[s.last] - pos[s.first] + 1 > MAX_CLAUSES or by[s.last].end_ms - by[s.first].start_ms > MAX_SENTENCE_MS]
        return [f"句子 {s.first}–{s.last} 太长（超过 {MAX_CLAUSES} 个分句或 {MAX_SENTENCE_MS // 1000} 秒），请按意思拆成几句"
                for s in long]
