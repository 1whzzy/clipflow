"""细节定位 Agent: where in the picture the detail a line names is (the published "zoom frame").

When she says 袖口 / 领子 / 下摆 over a shot of her, the published edits blur the picture and keep that part sharp
inside a thin white frame (docs/EDIT_STUDY.md §三). Code finds the lines; this agent finds the place in one frame.
"""
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .base import DATA_NOTICE, Agent
from .vision import _image


class DetailInput(BaseModel):
    product: str
    category: str
    detail: str  # the word she says, e.g. 袖口
    line: str  # the whole line, for context
    path: str  # the frame, a JPEG on disk


class DetailAnswer(BaseModel):
    """found=false when that detail of this product can't be clearly seen in the frame."""

    found: bool
    box: list[float] | None = None  # [left, top, right, bottom] as shares of the frame's width and height
    note: str = ""


class DetailAgent(Agent[DetailInput, DetailAnswer]):
    name = "detail"
    title = "细节定位"
    prompt_id = "detail"
    input_model = DetailInput
    output_model = DetailAnswer
    tier = "vision"
    max_attempts = 2

    def messages(self, inp):
        text = (f"{DATA_NOTICE}\n商品：{inp.product}（{inp.category}）\n她说的这句：{inp.line}\n"
                f"要找的细节：{inp.detail}")
        image = _image(inp.path) if Path(inp.path).exists() else {"type": "text", "text": "（图片缺失）"}
        image = {**image, "image_url": {**image["image_url"], "detail": "high"}} if "image_url" in image else image
        return [SystemMessage(self.prompt.body), HumanMessage(content=[{"type": "text", "text": text}, image])]

    def check(self, inp, out):
        if not out.found:
            return []
        b = out.box
        if not b or len(b) != 4:
            return ["found=true 时 box 必须是 4 个数：[left, top, right, bottom]"]
        if not all(0 <= v <= 1 for v in b) or b[2] <= b[0] or b[3] <= b[1]:
            return ["box 必须在 0–1 之间，且 right > left、bottom > top"]
        return []
