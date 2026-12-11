"""开头 Agent: which of her own sentences should open the video. The editors open on the piece and its strongest point
(「这个树莓粉的毛衣主打的就是一个颜色超级好看」); a narration picked from her livestream talk often opens on whatever she
was saying when the good stretch began (「你穿个打底裤，它是不是盖住屁股了，对呀」, 红蔷迷梦, 2026-12-07). One call a
video: a sentence of hers from elsewhere in the replay put first, and the weak lead-in it replaces left out."""
from pydantic import BaseModel

from ..contracts import Product
from .base import Agent


class HookCandidate(BaseModel):
    n: int
    text: str
    topic: str = ""


class HeadLine(BaseModel):
    seq: int
    text: str


class TimedLine(HeadLine):
    secs: float  # how long she takes to say it


class TimedCandidate(HookCandidate):
    secs: float
    in_head: int = -1  # its seq in head when it is already in the narration (chosen, it moves to the front), else -1


class HookInput(BaseModel):
    product: Product
    head: list[TimedLine]  # the narration's first sentences, as it stands
    candidates: list[TimedCandidate]  # her sentences from elsewhere in the replay that could open it


class HookAnswer(BaseModel):
    """The opening: a candidate put first (or -1 to keep the narration's own), and how many of its first sentences go."""

    hook: int = -1
    drop_head: int = 0
    why: str = ""


MAX_DROP = 3
LONGEST_HOOK_S = 7.0  # a first line longer than this is never kept as the opening (the editors' run 2-5 s)


class HookAgent(Agent[HookInput, HookAnswer]):
    name = "hook"
    title = "开头选句"
    prompt_id = "hook"
    input_model = HookInput
    output_model = HookAnswer
    tier = "check"
    max_attempts = 2

    def check(self, inp, out):
        problems = []
        if out.hook != -1 and out.hook not in {c.n for c in inp.candidates}:
            problems.append(f"hook 只能是候选的 n 或 -1，不能是 {out.hook}")
        if not 0 <= out.drop_head <= min(MAX_DROP, max(0, len(inp.head) - 1)):
            problems.append(f"drop_head 只能是 0–{min(MAX_DROP, max(0, len(inp.head) - 1))}")
        # a long first line kept as the opening breaks rule 2 (一帘竹吟, 2026-12-09: an 11.8 s line kept)
        if out.hook == -1 and not out.drop_head and inp.head and inp.head[0].secs > LONGEST_HOOK_S and inp.candidates:
            problems.append(f"现在的第一句有 {inp.head[0].secs} 秒，太长，是中段内容，不能当开头：从候选里换一句短而有力的"
                            f"（drop_head 填 0，它留在后面）")
        return problems
