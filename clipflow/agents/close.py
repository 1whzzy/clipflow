"""收尾 Agent: which of her own sentences should close the video. The editors end on a line that sums the piece up — how
to wear it, who it suits, a verdict (「这个裤子其实很好搭，你配彩色呀，你配基础色是都没问题啊」); a narration cut from her
livestream talk often stops on whatever detail she reached (「它是这种防风领的」, 寒屿清川, 2026-12-08). One call a video:
a sentence of hers from elsewhere in the replay put last, and the weak tail it replaces left out."""
from pydantic import BaseModel

from ..contracts import Product
from .base import Agent
from .hook import HeadLine, HookCandidate


class CloseInput(BaseModel):
    product: Product
    tail: list[HeadLine]  # the narration's last sentences, as it stands (seq 0 = the earliest of them)
    candidates: list[HookCandidate]  # her sentences from elsewhere in the replay that could close it
    need_secs: float = 0  # a line was taken out of its end: a closing sentence at least this long must be chosen


class CloseAnswer(BaseModel):
    """The ending: a candidate put last (or -1 to keep the narration's own), and how many of its last sentences go."""

    close: int = -1
    drop_tail: int = 0
    why: str = ""


MAX_DROP = 3


class CloseAgent(Agent[CloseInput, CloseAnswer]):
    name = "close"
    title = "收尾选句"
    prompt_id = "close"
    input_model = CloseInput
    output_model = CloseAnswer
    tier = "check"
    max_attempts = 2

    def check(self, inp, out):
        problems = []
        if out.close != -1 and out.close not in {c.n for c in inp.candidates}:
            problems.append(f"close 只能是候选的 n 或 -1，不能是 {out.close}")
        if inp.need_secs > 0 and out.close == -1:
            problems.append("need_secs 大于 0：必须从候选里选一句收尾，不能填 -1")
        if not 0 <= out.drop_tail <= min(MAX_DROP, max(0, len(inp.tail) - 1)):
            problems.append(f"drop_tail 只能是 0–{min(MAX_DROP, max(0, len(inp.tail) - 1))}")
        return problems
