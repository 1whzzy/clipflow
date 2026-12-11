"""The rule library: editing and compliance rules checked by code, not by prompts.

Rules come from config.yaml (`rules`, `selling_point_priority`), which collects the editor SOP,
the V1.0 workflow's review checklist and the review of the first pilot video. Checking them in code makes them
explainable and testable; the compliance agent only handles what rules can't (exaggeration,
misleading comparisons).
"""
import re
from dataclasses import dataclass, field

from .contracts import Finding, Plan, Product
from .settings import config


# Findings a reviewer may NOT waive: they are fact and compliance errors, and the pilot's target
# for them in delivered videos is zero (spec 2.2). Everything else (structure, variety, the
# compliance agent's style findings) a reviewer may accept, with a reason.
# Content rules select_quotes also checks on its own pick (agents/script.py, with retries). In slice
# mode a rework for one of these asks the same agent the same thing again; on the real runs it never
# helped and cost ~85 s (pick + storyboard + footage match), so the finding goes to the reviewer.
PICK_CHECKS = {
    "rule.banned_word", "rule.price_unverified", "rule.unverified_claim", "rule.hesitation",
    "rule.opening_connective", "rule.too_short", "rule.order_talk",
}
MUST_FIX = {
    "rule.banned_word", "rule.price_unverified", "rule.price_mismatch", "rule.unverified_claim",
    "rule.caption_edit", "rule.too_short", "rule.order_talk", "rule.edges",
}
# A plan under this share of the shortest allowed length isn't a video: the replay simply doesn't
# talk about the product long enough (2026-11-27: a 4 s "video" from a replay part with one mention).
TOO_SHORT_SHARE = 0.5


def order_talk(text: str, patterns: list[str]) -> str | None:
    """Size, weight or ordering talk in this text (2026-11-30 review: it doesn't explain the product)."""
    for p in patterns:
        if m := re.search(p, text):
            return m.group(0)
    return None


@dataclass(frozen=True)
class Bar:
    """What a video must reach to be approved: the edit approved on 2026-11-30 (22 pictures in 32.6 s, the
    longest 2.7 s, a third of it product close-ups), with a little room."""

    max_average_picture_ms: int = 2200
    max_picture_ms: int = 3600  # a phrase is never cut to shorten a picture
    max_talking_ms: int = 20_000  # her picture while she talks on is held (2026-12-03 review; 野序逐光 holds 19 s)
    min_product_share: float = 0.2
    min_anchor_share: float = 0.35  # her on screen (the approved edit: 0.67), and the opening is her
    max_caption_chars: int = 14
    min_caption_ms: int = 300
    max_peak_db: float = -1.0
    min_length_share: float = 0.7  # of the shortest length asked for


@dataclass(frozen=True)
class Rules:
    opening_connectives: list[str] = field(default_factory=list)
    hesitations: list[str] = field(default_factory=list)
    deictic: list[str] = field(default_factory=list)
    claim_terms: list[str] = field(default_factory=list)
    protected_terms: list[str] = field(default_factory=list)
    banned_words: list[str] = field(default_factory=list)
    banned_word_exceptions: list[str] = field(default_factory=list)
    max_support_points: int = 2
    max_same_shot_type_in_a_row: int = 2
    caption_cue_chars: int = 16
    min_quote_ms: int = 1200
    opening_hedges: list[str] = field(default_factory=list)
    max_quote_ms: int = 12000
    max_quotes: int = 6
    max_per_point: int = 2
    live_room_phrases: list[str] = field(default_factory=list)
    list_markers: list[str] = field(default_factory=list)
    picture_distractions: list[str] = field(default_factory=list)
    order_talk: list[str] = field(default_factory=list)  # patterns: sizes, weights, ordering (not about the product)
    chat_phrases: list[str] = field(default_factory=list)  # said to the live room, not about the product
    invented_lines: list[str] = field(default_factory=list)
    undercuts: list[str] = field(default_factory=list)
    cut_lead_ms: int = 120  # room before a quote's first word
    cut_tail_ms: int = 350  # room after its last word, so the syllable isn't clipped
    min_ending_ms: int = 2500  # a closing line shorter than this ends the video abruptly
    end_card: bool = False  # the product name / colours / price card over the last shot
    fade_out_ms: int = 500  # the video and its sound fade out over the last shot's final moment  # complaints that undercut the product, anywhere in a video
    finish: bool = True  # the house editing style (clipflow/finish.py) and its quality bar
    showcase_packaging: bool = False  # optional title, callouts and movement on product cutaways
    lift_product_footage: bool = False  # mildly lift shadows in product cutaways and try-on footage
    hide_product_specs: bool = False  # leave spoken specs in audio, omit their on-screen text
    retail_graphics: bool = False  # add a product watermark and style feature labels as stickers
    # who the anchor is, for the tag the shop's editors put in the top corner: {name: {height, weight, top, bottom}}
    # (cm, 斤, and how she calls her figure when showing a top / trousers or a skirt). No entry: no tag.
    hosts: dict[str, dict] = field(default_factory=dict)
    # who is on screen in each replay: {path or path prefix: host}. The product sheet names who launched the product,
    # and its footage may come from another host's stream (奶芙蜜桃, sheet 颜颜, cut from 科科's 10.6, 2026-12-07)
    replay_hosts: dict[str, str] = field(default_factory=dict)
    progress_mascot: bool = True  # a small daisy walks along the bottom edge as the video plays, as theirs do
    bar: Bar = Bar()
    caption_fixes: dict[str, str] = field(default_factory=dict)  # ASR mishearings → the right words, in captions  # in a frame's action: not for the screen
    selling_point_priority: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(cls) -> Rules:
        cfg = config()
        r = cfg.get("rules", {})
        r = {**r, "bar": Bar(**cfg.get("quality_bar", {}))}
        return cls(**{k: r[k] for k in cls.__dataclass_fields__ if k in r},
                   selling_point_priority=cfg.get("selling_point_priority", {}))

    def priority_for(self, product: Product) -> tuple[str, list[str]]:
        """(rule id, order). Falls back to 其他 for categories the team hasn't written a rule for."""
        band = "200以下" if (product.price or 0) < 200 else "200以上"
        for key in (f"{product.category}_{band}", product.category):
            if key in self.selling_point_priority:
                return f"rule:priority.{key}", self.selling_point_priority[key]
        return "rule:priority.其他", self.selling_point_priority.get("其他", [])

    def unverified_claims(self, text: str, product: Product) -> list[str]:
        return [t for t in self.claim_terms if t in text and t not in product.verified_claims]


# "169元", "169块", "价格…来169", "只要99": a number said as a price, with or without a unit.
PRICE = re.compile(r"(\d{2,5})\s*(?:元|块|米)|(?:价格|到手|只要|仅需|开到|来)\D{0,6}?(\d{2,5})")


def plan_rule_findings(plan: Plan, product: Product, rules: Rules) -> list[Finding]:
    """Deterministic checks over a plan. `fix` findings send it back for one rework; those in MUST_FIX
    then block approval and delivery until a person fixes them (nodes/_human.py).

    A banned word is must-fix, not an immediate stop: in slice mode the system picked that line, so a
    rework can pick another one. Stopping the whole run (as the first version did) threw away a good
    plan over one line."""
    out: list[Finding] = []
    for shot in plan.shots:
        text = f"{shot.line} {shot.caption}"
        checked = text
        for ok in rules.banned_word_exceptions:  # 「第一点」 counts a point; it isn't 「第一名」
            checked = checked.replace(ok, "")
        for w in rules.banned_words:
            if w in checked:
                out.append(Finding(rule_id="rule.banned_word", severity="fix", seq=shot.seq,
                                   detail=f"极限词「{w}」", fix_at="content"))
        for t in rules.unverified_claims(text, product):
            out.append(Finding(rule_id="rule.unverified_claim", severity="fix", seq=shot.seq,
                               detail=f"「{t}」不在商品资料 verified_claims 里", fix_at="content"))
        for m in PRICE.finditer(text):
            said = float(m.group(1) or m.group(2))
            if product.price is None or said != float(product.price):
                out.append(Finding(rule_id="rule.price_mismatch", severity="fix", seq=shot.seq,
                                   detail=f"价格「{m.group(0)}」与商品资料（{product.price}）不符", fix_at="content"))
            elif not product.price_verified:
                out.append(Finding(rule_id="rule.price_unverified", severity="fix", seq=shot.seq,
                                   detail="价格尚未核实（price_verified=false），不能出现在成片里", fix_at="content"))
        if w := order_talk(text, rules.order_talk):
            out.append(Finding(rule_id="rule.order_talk", severity="fix", seq=shot.seq, fix_at="content",
                               detail=f"尺码/下单话术「{w}」，和商品卖点无关"))
        for h in rules.hesitations:
            if h in shot.line:
                out.append(Finding(rule_id="rule.hesitation", severity="fix", seq=shot.seq,
                                   detail=f"含犹豫/口头禅「{h}」", fix_at="content"))
    first = plan.shots[0]
    if first.purpose != "hook":
        out.append(Finding(rule_id="rule.hook_first", severity="fix", seq=first.seq, detail="首镜必须是钩子"))
    if any(first.line.startswith(c) for c in rules.opening_connectives):
        out.append(Finding(rule_id="rule.opening_connective", severity="fix", seq=first.seq,
                           detail="第一句以连接词开头，单独听不懂", fix_at="content"))
    run, prev = 0, None
    for shot in plan.shots:
        run = run + 1 if shot.shot_type == prev else 1
        prev = shot.shot_type
        if run > rules.max_same_shot_type_in_a_row:
            out.append(Finding(rule_id="rule.shot_variety", severity="fix", seq=shot.seq,
                               detail=f"连续 {run} 个 {shot.shot_type} 画面"))
    lo, hi = plan.target_ms
    if plan.total_ms < lo * TOO_SHORT_SHARE:
        out.append(Finding(rule_id="rule.too_short", severity="fix", seq=plan.shots[-1].seq, fix_at="content",
                           detail=f"全片只有 {plan.total_ms / 1000:.1f} 秒，要求 {lo / 1000:.0f}–{hi / 1000:.0f} 秒："
                                  "素材里这件商品讲得太少，换一场回放或换素材，不能直接出片"))
    if plan.shots[-1].purpose not in ("ending", "cta"):
        out.append(Finding(rule_id="rule.no_ending", severity="fix", seq=plan.shots[-1].seq, fix_at="content",
                           detail="最后一镜不是结尾：成片要以购买理由或号召收尾"))
    for shot in plan.shots:
        if shot.clip is None:
            out.append(Finding(rule_id="rule.missing_footage", severity="note", seq=shot.seq,
                               detail="没有匹配到素材，进入补拍清单", fix_at="assets"))
    unique = {(f.rule_id, f.seq, f.detail): f for f in out}  # line and caption often say the same thing
    return list(unique.values())


def caption_edit_problems(new_text: str, allowed_words: set[str], product: Product, rules: Rules) -> list[str]:
    """A caption fix may only use product words or words already said in the transcript
    (this is what would have blocked the model's guess 一体织)."""
    problems = [f"「{t}」未经核实" for t in rules.unverified_claims(new_text, product)]
    problems += [f"「{t}」不在商品资料或转写稿里" for t in rules.protected_terms + rules.claim_terms
                 if t in new_text and t not in allowed_words]
    return problems
