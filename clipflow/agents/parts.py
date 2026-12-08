"""素材细节标注 Agent: what each product clip shows, part by part, so footage can be found for what is being said.

The library knew a clip's shot type and colour only (detail_fit, 白色): a line about the collar got whichever detail clip
came first in the table, the hem or the cuff as likely as the collar (2026-12-04). Two frames of each clip, a few clips a
call, against a fixed list of parts; code then ranks clips by the parts a line names (nodes/plan.footage_rank).
"""
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .base import DATA_NOTICE, Agent
from .vision import _image

PARTS = ("整体", "背面", "侧面", "领口", "袖子", "袖口", "下摆", "门襟", "纽扣", "拉链", "口袋", "帽子", "腰头", "裤脚",
         "面料纹理", "花边", "印花", "内里", "吊牌")


class ClipFrames(BaseModel):
    index: int
    paths: list[str]


class PartsInput(BaseModel):
    product: str
    category: str
    clips: list[ClipFrames]


class ClipParts(BaseModel):
    index: int
    parts: list[str]  # from PARTS: what is clearly in view
    how: Literal["worn", "hanging", "flat", "hand", "other"]
    note: str = ""  # one short line: what the clip shows


class PartsAnswer(BaseModel):
    """One entry per clip."""

    clips: list[ClipParts]


class PartsAgent(Agent[PartsInput, PartsAnswer]):
    name = "parts"
    title = "素材细节标注"
    prompt_id = "parts"
    input_model = PartsInput
    output_model = PartsAnswer
    tier = "vision"

    def messages(self, inp):
        parts: list = [{"type": "text", "text": f"{DATA_NOTICE}\n商品：{inp.product}（{inp.category}）。可选部位：{'、'.join(PARTS)}"}]
        for c in inp.clips:
            parts.append({"type": "text", "text": f"素材 index={c.index}："})
            for p in c.paths:
                parts.append(_image(p) if Path(p).exists() else {"type": "text", "text": "（图片缺失）"})
        return [SystemMessage(self.prompt.body), HumanMessage(content=parts)]

    def check(self, inp, out):
        want = {c.index for c in inp.clips}
        got = [c.index for c in out.clips]
        problems = []
        if missing := sorted(want - set(got)):
            problems.append(f"缺少这些素材的标注：{missing}")
        if extra := sorted(set(got) - want):
            problems.append(f"这些 index 不存在：{extra}")
        if wrong := sorted({p for c in out.clips for p in c.parts} - set(PARTS)):
            problems.append(f"parts 只能从可选部位里选，不能是：{wrong}")
        return problems
