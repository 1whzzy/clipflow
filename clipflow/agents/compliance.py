"""合规审核 Agent (V2.0 §5.5): the semantic half of auto_review. It only judges; it never rewrites.

Two channels: code rules run first (banned words, prices, unverified claims, structure), then the
model looks for what rules can't see (exaggerated effects, medical hints, misleading comparisons,
pushy wording). The final verdict is computed in code, so the model can never overrule a rule hit.
"""
from typing import Literal

from pydantic import BaseModel, Field

from ..contracts import Finding, Product, Review
from .base import Agent


class ReviewShot(BaseModel):
    seq: int
    purpose: str
    line: str
    caption: str


class ComplianceInput(BaseModel):
    product: Product
    plan_version: int
    shots: list[ReviewShot]
    rule_findings: list[Finding] = []  # already found by code; shown so the model doesn't repeat them


class LlmFinding(BaseModel):
    seq: int
    kind: Literal["exaggeration", "medical", "comparison", "pushy", "mismatch", "other"]
    severity: Literal["fix", "note"]
    detail: str
    suggestion: str = ""


class ComplianceAnswer(BaseModel):
    """Problems the rules did not catch. Empty list if there are none."""

    findings: list[LlmFinding] = Field(default=[])


class ComplianceAgent(Agent[ComplianceInput, ComplianceAnswer]):
    name = "compliance"
    title = "合规审核"
    prompt_id = "compliance"
    input_model = ComplianceInput
    output_model = ComplianceAnswer
    tier = "reasoning"

    def check(self, inp, out):
        seqs = {s.seq for s in inp.shots}
        return [f"镜头 {f.seq} 不存在" for f in out.findings if f.seq not in seqs]


class VettedQuotes(BaseModel):
    """The model's findings on the anchor's lines, checked right after they were picked (slice mode).
    By line text, so auto_review can reuse them for any plan made of exactly these lines."""

    findings_by_text: dict[str, list[LlmFinding]]


ROLE_PURPOSE = {"opening": "hook", "middle": "selling_point", "ending": "ending"}


def quote_input(product: Product, quotes) -> ComplianceInput:
    """The compliance question for a list of quotes, before there is a plan (version 0)."""
    return ComplianceInput(product=product, plan_version=0, shots=[
        ReviewShot(seq=q.seq, purpose=ROLE_PURPOSE[q.role], line=q.text, caption=q.text) for q in quotes])


def vetted(quotes, answer: ComplianceAnswer) -> VettedQuotes:
    text = {q.seq: q.text for q in quotes}
    out: dict[str, list[LlmFinding]] = {t: [] for t in text.values()}
    for f in answer.findings:
        out[text[f.seq]].append(f)
    return VettedQuotes(findings_by_text=out)


def reuse(checked: VettedQuotes, shots: list[ReviewShot], proofread: dict[str, str] | None = None
          ) -> ComplianceAnswer | None:
    """The earlier answer for these shots, when every shot says and shows exactly a checked line (its
    caption the line itself, or the line with recognition errors fixed: `proofread`); None when
    anything changed (a reviewer's caption, a different line), so the model is asked again."""
    known, fixed = checked.findings_by_text, proofread or {}
    if not shots or any(s.caption not in (s.line, fixed.get(s.line)) or s.line not in known for s in shots):
        return None
    return ComplianceAnswer(findings=[f.model_copy(update={"seq": s.seq}) for s in shots for f in known[s.line]])


def verdict(plan_version: int, rule_findings: list[Finding], answer: ComplianceAnswer | None) -> Review:
    llm = [Finding(rule_id=f"llm.{f.kind}", severity=f.severity, seq=f.seq, detail=f.detail,
                   suggestion=f.suggestion, fix_at="content") for f in (answer.findings if answer else [])]
    findings = rule_findings + llm
    severities = {f.severity for f in findings}
    if "block" in severities:
        v = "hard_fail"
    elif "fix" in severities:
        v = "revise"
    elif findings or answer is None:  # answer None = the model step was unavailable: pass, but flag it
        v = "pass_with_flag"
    else:
        v = "pass"
    return Review(plan_version=plan_version, verdict=v, findings=findings)
