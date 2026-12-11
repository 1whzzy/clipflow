"""脚本生成 Agent (V2.0 §5.1), two tasks with one output idea: the words of the video, in order.

- Slice mode (`select_quotes`): pick the anchor's own clauses. The model answers with line numbers
  only; code copies the text from the transcript, so a quote can never be misquoted or invented.
- Material mode (`prepare_script`): split a script into lines. A final script is split, never
  reworded; code checks the lines join back to the original text.
"""
import re
from typing import Literal

from pydantic import BaseModel, Field

from ..contracts import FrameTag, Line, Ms, Product, Quote, QuoteList, ScriptInput, ScriptLine, ScriptLines
from ..rules import PRICE, order_talk
from .base import Agent
from .locate import line_text


def jumps(out) -> int:
    """How many times the quotes jump in the source: a quote that starts right after the previous one
    ends (the next clause number) runs on from it and isn't a jump."""
    qs = out.quotes
    return sum(1 for a, b in zip(qs, qs[1:]) if b.line_ids[0] != a.line_ids[-1] + 1)


class QuoteRules(BaseModel):
    target_ms: tuple[Ms, Ms]
    focus: list[str] = []  # the user's chosen selling points: lead with these when the anchor says them
    hook_style: str = "any"
    hook_keywords: list[str] = []
    must_mention: list[str] = []
    opening_connectives: list[str] = []
    hesitations: list[str] = []
    claim_terms: list[str] = []
    # From the real runs: half-second fragments, one point said three times, live-room lines.
    min_quote_ms: Ms = 1200  # shorter pieces sound cut off
    min_ending_ms: Ms = 2500  # a closing line shorter than this ends the video abruptly
    # the hook: a 7 s opening that never got to its point lost the viewer (2026-11-28). The prompt asks for
    # about 6 s; the check allows half a second more, so a 6.1 s hook isn't worth a 30 s retry
    max_opening_ms: Ms = 6500
    opening_hedges: list[str] = []  # words that undercut the hook (只是说, 但是, …); no line may start with one
    undercuts: list[str] = []  # complaints (有点紧 …) that no line may contain
    max_quote_ms: Ms = 12000  # longer stretches ramble (repeats are caught on their own)
    max_quotes: int = 6
    deictic: list[str] = []  # 你看 / 看见了吗: only where the picture shows the item
    max_support: int = 2  # SOP 2.2.2: one main selling point and at most two supporting ones
    max_per_point: int = 2  # the same point at most twice
    live_room_phrases: list[str] = []  # lines that only make sense inside the live room
    # the anchor's own numbering (这是第一点): cut out of its list, it points at a list the viewer never hears
    list_markers: list[str] = []
    # auto_review's must-fix word rules, checked here too: a banned word found only after the
    # storyboard cost a whole rework (pick + storyboard + footage match, ~85 s; 2026-11-28)
    banned_words: list[str] = []
    banned_word_exceptions: list[str] = []
    order_talk: list[str] = []


class RefHook(BaseModel):
    """An opening of a top video in the same category (the knowledge base): a style reference."""

    case_id: str
    hook_type: str = ""
    text: str
    gmv: float | None = None


class SelectInput(BaseModel):
    product: Product
    asset_id: str
    clauses: list[Line]  # word-level clauses inside the located blocks
    tags: list[FrameTag] = []  # what the picture shows around each clause
    rules: QuoteRules
    reference_hooks: list[RefHook] = []  # retrieved: how the category's best sellers open
    rework_notes: list[str] = []  # auto_review findings when this is a rework
    # clause number → why the compliance review would send it back (screened ahead of time,
    # clipflow/screening.py): picking around these saves a whole second pick
    risky: dict[int, str] = {}
    # clauses with a pause after / before them (the knowledge base's voice model): a quote cut out there
    # starts and ends cleanly; elsewhere she runs straight on and the cut is heard (2026-11-28 review)
    pause_after: list[int] = []
    pause_before: list[int] = []
    take: int = 0  # another answer to the same question (the picker's answers vary; the second is kept in hand)


class PickedQuote(BaseModel):
    seq: int
    line_ids: list[int] = Field(min_length=1, description="consecutive clause numbers")
    role: Literal["opening", "middle", "ending"]
    point: str
    hook_type: str = ""
    reason: str = ""


class SelectAnswer(BaseModel):
    """The clauses to use, in the order they should play."""

    # the model adds up the seconds of its own pick before answering: first attempts used to hand in
    # one 6 s quote, then three, and reach 30 s only on the third call (2026-11-28)
    total_seconds: float = 0.0
    quotes: list[PickedQuote] = Field(min_length=1)


def clause_text(line) -> str:
    """A clause as for 商品定位, plus its length in seconds: the model adds those up for the 30-45 s
    target instead of subtracting clock times in its head (the most common reason a pick was
    retried, 2026-11-28)."""
    number, times, text = line_text(line).split("	", 2)
    return f"{number}	{times}	{(line.end_ms - line.start_ms) / 1000:.1f}s	{text}"


def picture_word(tags: list[FrameTag], line) -> str:
    """What the picture shows while this clause is said, in one word for the picker: 清楚 / 部分 /
    看不到 / 别的款, or 无 when no frame was tagged then."""
    seen = [t for t in tags if line.start_ms - 1000 <= t.at_ms <= line.end_ms + 1000]
    if not seen:
        return "无"
    if sum(t.same_item == "no" for t in seen) * 2 > len(seen):
        return "别的款"
    if any(t.product_visible == "clear" for t in seen):
        return "清楚"
    return "部分" if any(t.product_visible == "partial" for t in seen) else "看不到"


def tag_text(t: FrameTag) -> str:
    """One frame tag as 'time<TAB>shot<TAB>visible<TAB>same item<TAB>color<TAB>action'."""
    return "\t".join([f"{t.at_ms / 1000:.1f}s", t.shot_type, f"商品{t.product_visible}", f"同款{t.same_item}",
                      t.color or "", t.action or ""])


class SelectQuotesAgent(Agent[SelectInput, SelectAnswer]):
    name = "select_quotes"
    title = "脚本生成（切片：挑选主播原话）"
    prompt_id = "select_quotes"
    input_model = SelectInput
    output_model = SelectAnswer
    tier = "pick"
    text_fields = {"clauses": clause_text}
    # 452 frame tags were 21,800 characters of a 温润素言 pick, six times the anchor's words: the model now
    # gets one word per clause (what the picture shows while it is said); code keeps the tags
    hidden_fields = {"tags", "pause_after", "pause_before", "take"}

    def format_line(self, name, fmt, item, inp):
        if name != "clauses":
            return fmt(item)
        number, times, seconds, text = fmt(item).split("\t", 3)
        if item.i in inp.pause_before:
            text = "‖" + text
        if item.i in inp.pause_after:
            text += "‖"
        return f"{number}\t{times}\t{seconds}\t{picture_word(inp.tags, item)}\t{text}"

    def check(self, inp, out):
        """Integrity: the picked lines must exist, be consecutive and not be used twice."""
        by_i = {c.i: c for c in inp.clauses}
        problems, used = [], set()
        for q in out.quotes:
            if bad := [i for i in q.line_ids if i not in by_i]:
                problems.append(f"第 {q.seq} 段：行号 {bad} 不存在")
                continue
            if q.line_ids != list(range(q.line_ids[0], q.line_ids[0] + len(q.line_ids))):
                problems.append(f"第 {q.seq} 段：行号必须连续")
            if dup := used & set(q.line_ids):
                problems.append(f"第 {q.seq} 段：行 {sorted(dup)} 已在别的段里用过")
            used |= set(q.line_ids)
        return problems

    # editorial preferences a reviewer can judge at a glance: a note, not another 20-45 s pick
    # (2026-11-28: a third attempt only to merge 「蓝色衬肤」 and 「蓝色配搭」 into one point)
    MINOR = ("犹豫/口头禅", "缺点", "直播间里成立", "尺码/下单话术", "编号", "削弱", "预告了", "剪出来像从半句开始", "中段讲了", "出现了", "没有停顿", "跳了")

    def worth_a_retry(self, warnings):
        return [w for w in warnings if not any(m in w for m in self.MINOR)]

    def score(self, inp, out, warnings):
        """Fewer broken rules first, then closer to the target length: of two picks that both miss
        30 s, the 21 s one beats the 5 s one (2026-11-28: counting rules alone kept the 5 s pick)."""
        total = sum(quote_ms(inp, q) for q in out.quotes)
        lo, hi = inp.rules.target_ms
        return (len(self.worth_a_retry(warnings)), max(0, lo - total) + max(0, total - hi), len(warnings),
                jumps(out))

    def quality(self, inp, out):
        """Editing rules. Unverified claims and prices are also hard-blocked later by auto_review."""
        r, p = inp.rules, inp.product
        problems = []
        for q in out.quotes:
            text = quote_text(inp, q)
            for h in r.hesitations:
                if h in text:
                    problems.append(f"第 {q.seq} 段含犹豫/口头禅「{h}」")
            for t in r.claim_terms:
                if t in text and t not in p.verified_claims:
                    problems.append(f"第 {q.seq} 段说了未核实的材质/工艺「{t}」")
            if q is not out.quotes[0] and (h := next((h for h in r.opening_hedges if text.startswith(h)), None)):
                problems.append(f"第 {q.seq} 段以「{h}」开头，是在削弱卖点：换一句")
            if u := next((u for u in r.undercuts if u in text), None):
                problems.append(f"第 {q.seq} 段说了「{u}」，是在说商品的缺点：换一句")
            if q is not out.quotes[0] and any(text.startswith(c) for c in r.opening_connectives):
                problems.append(f"第 {q.seq} 段以「{text[:2]}」开头，剪出来像从半句开始：从前一句开始选，或换一句")
            for w in r.live_room_phrases:
                if w in text:
                    problems.append(f"第 {q.seq} 段「{w}」只在直播间里成立，短视频观众听不懂，换一句")
            if w := order_talk(text, r.order_talk):
                problems.append(f"第 {q.seq} 段含尺码/下单话术「{w}」，和商品好在哪无关：换一句")
            for w in r.list_markers:
                if w in text:
                    problems.append(f"第 {q.seq} 段带着主播的编号「{w}」，剪出来观众听不到前后几点："
                                    "选到编号之前为止，或换一句")
            if flagged := sorted({inp.risky[i] for i in q.line_ids if i in inp.risky}):
                problems.append(f"第 {q.seq} 段有审核会打回的句子（{'、'.join(flagged)}，见 risky）：换一句")
            checked = text
            for ok in r.banned_word_exceptions:
                checked = checked.replace(ok, "")
            if w := next((w for w in r.banned_words if w in checked), None):
                problems.append(f"第 {q.seq} 段含极限词「{w}」（广告法禁用），换一句")
            if PRICE.search(text) and not p.price_verified:
                problems.append(f"第 {q.seq} 段说了价格，但价格尚未核实，不能出现在成片里：换一句")
            if (ms := quote_ms(inp, q)) < r.min_quote_ms:
                problems.append(f"第 {q.seq} 段只有 {ms / 1000:.1f} 秒，太碎；至少 {r.min_quote_ms / 1000:.1f} 秒，"
                                "可以连同前后句一起选")
            elif ms > r.max_quote_ms:
                problems.append(f"第 {q.seq} 段长达 {ms / 1000:.1f} 秒，最多 {r.max_quote_ms / 1000:.0f} 秒："
                                "只留最有说服力的那几句")
            if rep := repeated_clause(inp, q):
                problems.append(f"第 {q.seq} 段里「{rep}」说了两遍，去掉重复的那句")
            for d in r.deictic:
                if d in text and not shows_item(inp, q):
                    problems.append(f"第 {q.seq} 段说「{d}」，但那时画面里看不清商品：换一句，或选画面里商品清楚的那次")
        if len(out.quotes) > r.max_quotes:
            problems.append(f"选了 {len(out.quotes)} 段，最多 {r.max_quotes} 段：合并相邻的句子或删掉重复的")
        middle = [q.point for q in out.quotes if q.role == "middle"]
        if len(points := sorted(set(middle))) > 1 + r.max_support:
            problems.append(f"中段讲了 {len(points)} 个卖点 {points}，最多 1 个主推 + {r.max_support} 个辅助")
        for point in sorted(set(middle)):
            if (n := middle.count(point)) > r.max_per_point:
                problems.append(f"卖点「{point}」出现了 {n} 段，最多 {r.max_per_point} 段，只留讲得最好的")
        first = out.quotes[0]
        if (ms := quote_ms(inp, out.quotes[-1])) < r.min_ending_ms:
            problems.append(f"结尾只有 {ms / 1000:.1f} 秒，结束得太突然：结尾至少 {r.min_ending_ms / 1000:.1f} 秒，"
                            "选一句完整的购买理由（可以连同前后句一起选）")
        if inp.pause_after or inp.pause_before:  # only where the pauses are known
            for q in out.quotes:
                if q.line_ids[-1] not in inp.pause_after:
                    problems.append(f"第 {q.seq} 段结尾没有停顿（连着下一句）：剪出来会突然断开，尽量在 ‖ 处结尾")
                if q.line_ids[0] not in inp.pause_before:
                    problems.append(f"第 {q.seq} 段开头没有停顿（连着上一句）：会带进上一句的尾音，尽量从 ‖ 处开始")
        if (n := jumps(out)) > 2:
            problems.append(f"在直播里来回跳了 {n} 次，听起来像拼接：相邻的句子并成一段，或让下一段紧接上一段")
        if (ms := quote_ms(inp, first)) > r.max_opening_ms:
            problems.append(f"开头一段长达 {ms / 1000:.1f} 秒，最多 {r.max_opening_ms / 1000:.0f} 秒："
                            "开头要一句话抓住人，"
                            "只选到卖点那一句为止，或换一句短的")
        if first.role != "opening" or out.quotes[-1].role != "ending":
            problems.append("第一段必须是 opening，最后一段必须是 ending")
        opening = quote_text(inp, first)
        if any(opening.startswith(c) for c in r.opening_connectives):
            problems.append("第一句以连接词开头，单独听不懂")
        if hedge := next((h for h in r.opening_hedges if h in opening), None):
            problems.append(f"开头里的「{hedge}」削弱了卖点：开头只选到卖点为止（去掉后面的句子编号），或换一句")
        if promise := unfinished_promise(opening):
            problems.append(f"开头预告了「{promise}」却没有在开头里讲完，观众等不到下文："
                            "开头换成一句直接说出商品最特别的卖点或效果的话（如“黄黑皮穿这个颜色很显白”），"
                            "不要用预告、列举的开场")
        if r.hook_keywords and not any(k in opening for k in r.hook_keywords):
            problems.append(f"第一句必须说到 {r.hook_keywords} 之一")
        total = sum(quote_ms(inp, q) for q in out.quotes)
        lo, hi = r.target_ms
        if not lo <= total <= hi:
            problems.append(f"总时长 {total / 1000:.1f} 秒，要求 {lo / 1000:.0f}–{hi / 1000:.0f} 秒")
        return problems


# An opening that announces a list (「这个大衣有两个…穿法，一种是…」) and is cut before the list is over
# leaves the viewer waiting for the rest (2026-11-28 review). It may only stay if the opening itself
# gets to the next item.
PROMISE = re.compile(r"(?:[两二三四五几]|好几)(?:个|种|款|招|套|点|大)[^，,。！？]{0,8}?"
                     r"(?:穿法|搭法|方法|办法|理由|优点|好处|卖点|亮点|特点|颜色|穿搭|搭配)"
                     r"|一种是|第一(?:个|种|点|是)")
GOES_ON = re.compile(r"另一种|另外一种|还有一种|第二|其次|再一个|另一个|另外一个")


def unfinished_promise(opening: str) -> str | None:
    """The announcing words, when the opening announces several things and doesn't get past the first."""
    m = PROMISE.search(opening)
    if m and not GOES_ON.search(opening[m.end():]):
        return m.group(0)
    return None


def quote_text(inp: SelectInput, q: PickedQuote) -> str:
    by_i = {c.i: c for c in inp.clauses}
    return "".join(by_i[i].text for i in q.line_ids)


def _plain(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?；;：:“”\"'…啊呀吧呢嘛哈]", "", text)


def repeated_clause(inp: SelectInput, q: PickedQuote) -> str | None:
    """A clause that repeats the one before it (「我正常穿的是穿M码,我正常穿的是M码」, 「冬天的呀,冬天的」)."""
    by_i = {c.i: c for c in inp.clauses}
    texts = [_plain(by_i[i].text) for i in q.line_ids]
    for a, b in zip(texts, texts[1:], strict=False):
        short, long = sorted((a, b), key=len)
        if len(short) >= 3 and (short in long or long.replace("穿", "") == short.replace("穿", "")):
            return short
    return None


def shows_item(inp: SelectInput, q: PickedQuote) -> bool:
    """True when the frames during this quote show the product clearly (no frames = can't tell = True)."""
    by_i = {c.i: c for c in inp.clauses}
    start, end = by_i[q.line_ids[0]].start_ms, by_i[q.line_ids[-1]].end_ms
    seen = [t for t in inp.tags if start <= t.at_ms <= end]
    return not seen or any(t.product_visible == "clear" and t.same_item != "no" for t in seen)


def quote_ms(inp: SelectInput, q: PickedQuote) -> int:
    by_i = {c.i: c for c in inp.clauses}
    return by_i[q.line_ids[-1]].end_ms - by_i[q.line_ids[0]].start_ms


def to_quotes(inp: SelectInput, out: SelectAnswer) -> QuoteList:
    return QuoteList(product=inp.product.name, quotes=[
        Quote(seq=q.seq, asset_id=inp.asset_id, line_ids=q.line_ids, text=quote_text(inp, q), role=q.role,
              point=q.point, hook_type=q.hook_type, reason=q.reason)
        for q in out.quotes
    ])


# ---- material mode --------------------------------------------------------------------------------

class ScriptTaskInput(BaseModel):
    product: Product
    script: ScriptInput
    focus: list[str] = []
    max_line_chars: int = 40
    target_ms: tuple[Ms, Ms] = (34_000, 40_000)  # the job's length; v1 of the prompt said 35-50 s whatever it asked
    chars_per_minute: int = 235  # the voice-over's pace with its pauses (measured 2026-12-03), to estimate a draft
    rework_notes: list[str] = []


PAUSE_MARKS = "，。！？；：、,.!?;:…—"


def mid_phrase_breaks(text: str, lines: list[str]) -> list[int]:
    """The seqs of lines (all but the last) that end where the original text has no punctuation: a final
    script split in the middle of a phrase reads as half a sentence, a pause, then the other half."""
    out, at = [], 0
    chars = [(i, ch) for i, ch in enumerate(text) if _norm(ch)]
    for k, line in enumerate(lines[:-1], start=1):
        at += len(_norm(line))
        if not 0 < at <= len(chars):
            break
        end = chars[at - 1][0]
        nxt = chars[at][0] if at < len(chars) else len(text)
        if not any(ch in PAUSE_MARKS for ch in text[end + 1:nxt]):
            out.append(k)
    return out


class ScriptAnswer(BaseModel):
    """The script as a list of lines (one caption each), in order."""

    lines: list[ScriptLine] = Field(min_length=1)


def _norm(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?；;：:“”\"'…]", "", text)


_AI_OPENING_CLICHES = (
    "试试这件", "试试这款", "今天给大家", "给大家推荐", "推荐这", "推荐一款",
    "来分享", "今天分享", "强烈推荐", "闭眼入",
)


class PrepareScriptAgent(Agent[ScriptTaskInput, ScriptAnswer]):
    name = "prepare_script"
    title = "脚本生成（素材带货：整理口播脚本）"
    prompt_id = "prepare_script"
    input_model = ScriptTaskInput
    output_model = ScriptAnswer
    tier = "creative"

    def check(self, inp, out):
        """Integrity: a final script is the customer's text; changing a word makes the output wrong."""
        if inp.script.status == "final" and _norm("".join(ln.text for ln in out.lines)) != _norm(inp.script.text):
            return ["定稿脚本只能拆句，不能增删改字；拼回去必须和原文一致"]
        if [ln.seq for ln in out.lines] != list(range(1, len(out.lines) + 1)):
            return ["句子序号必须从 1 开始连续编号"]
        return []

    def quality(self, inp, out):
        problems = []
        if long := [ln.seq for ln in out.lines if len(ln.text) > inp.max_line_chars]:
            problems.append(f"这些句子超过 {inp.max_line_chars} 字，请再拆开：{long}")
        if out.lines[0].role != "opening" or out.lines[-1].role != "ending":
            problems.append("第一句必须是 opening，最后一句必须是 ending")
        if inp.script.status == "final" and (half := mid_phrase_breaks(inp.script.text, [ln.text for ln in out.lines])):
            problems.append(f"这些句子在半句中间断开了，请改在标点处断：{half}")
        if inp.script.status != "final":
            first = out.lines[0].text.strip()
            first_len = len(_norm(first))
            if first_len < 8 or first_len > 24:
                problems.append(f"开头第 1 句（{first_len} 字）长度不合适，请控制在 10–22 字，短而有力一口气说完")
            if cliche := next((c for c in _AI_OPENING_CLICHES if c in first), None):
                problems.append(f"开头第 1 句包含生硬广告套话「{cliche}」，请改成真人主播口语钩子，直接抛显白/显瘦/颜色高级等具体好处")
            if inp.product.name and inp.product.name != inp.product.category and inp.product.name in first:
                problems.append(f"开头第 1 句不要生硬念款名「{inp.product.name}」，请改成自然口语（如「这件{inp.product.category}」）并直接给抓人亮点")
            ms = len(_norm("".join(ln.text for ln in out.lines))) * 60_000 // inp.chars_per_minute
            lo, hi = inp.target_ms
            if not lo <= ms <= hi * 1.05:  # 0.9 x lo let a 31 s draft through for 34-40 s
                problems.append(f"按每分钟 {inp.chars_per_minute} 字估算约 {ms / 1000:.0f} 秒，"
                                f"要求 {lo / 1000:.0f}–{hi / 1000:.0f} 秒：请增删内容")
        return problems


def to_script_lines(inp: ScriptTaskInput, out: ScriptAnswer) -> ScriptLines:
    return ScriptLines(product=inp.product.name, script_version=inp.script.version, lines=out.lines)
