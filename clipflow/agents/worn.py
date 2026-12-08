"""穿着识别 Agent: which of the shop's products is she wearing or showing in these frames? One question for several
outfit spans (clipflow/outfits.py), with a reference picture of each candidate product. Ingestion files a span under
the product seen there, so the knowledge base no longer depends on her naming it (2026-12-04, 亦安时予)."""
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .base import DATA_NOTICE, Agent
from .vision import Frame, _image


class Candidate(BaseModel):
    name: str
    category: str
    colors: list[str]
    reference_path: str  # a picture of the product itself (its footage, ingestion's clear frames)


class WornInput(BaseModel):
    candidates: list[Candidate]
    frames: list[Frame]


class WornTag(BaseModel):
    index: int
    product: str  # a candidate's name, or "无" when none of them is worn or shown clearly
    how: Literal["worn", "shown", "none"]
    sure: Literal["yes", "unsure"]
    note: str = ""


class WornAnswer(BaseModel):
    """One tag per input frame."""

    tags: list[WornTag]


NONE = "无"


class WornAgent(Agent[WornInput, WornAnswer]):
    name = "worn"
    title = "穿着识别"
    prompt_id = "worn"
    input_model = WornInput
    output_model = WornAnswer
    tier = "vision"

    def messages(self, inp):
        parts: list = [{"type": "text", "text": f"{DATA_NOTICE}\n候选商品（每件一张实拍参考图）："}]
        for c in inp.candidates:
            parts.append({"type": "text", "text": f"商品「{c.name}」（{c.category}，颜色：{'、'.join(c.colors)}）："})
            parts.append(_image(c.reference_path) if Path(c.reference_path).exists() else {"type": "text", "text": "（图缺失）"})
        parts.append({"type": "text", "text": "直播画面："})
        for f in inp.frames:
            parts.append({"type": "text", "text": f"帧 index={f.index}："})
            parts.append(_image(f.path) if Path(f.path).exists() else {"type": "text", "text": "（图片缺失）"})
        return [SystemMessage(self.prompt.body), HumanMessage(content=parts)]

    def check(self, inp, out):
        want, names = {f.index for f in inp.frames}, {c.name for c in inp.candidates} | {NONE}
        got = [t.index for t in out.tags]
        problems = []
        if missing := sorted(want - set(got)):
            problems.append(f"缺少这些帧的标注：{missing}")
        if extra := sorted(set(got) - want):
            problems.append(f"这些 index 不存在：{extra}")
        if wrong := sorted({t.product for t in out.tags} - names):
            problems.append(f"product 只能是候选商品名或「{NONE}」，不能是：{wrong}")
        return problems
