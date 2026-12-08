"""Compliance screening of the anchor's sentences ahead of time, so a clip run knows which lines the
review would send back before the quote picker chooses.

Two of three clip runs used to pick their lines, have the compliance check flag one of them (「一整套都
可以穿」 suggests the whole outfit is sold), and pick again: 40-90 s of the run. The sentences are
already in the library; screening them once (when a replay is filed, or by the backfill command)
lets the picker steer clear in its first pick.

The verdict is cached per sentence text, product sheet and prompt version, so a changed sheet (a new
verified claim) or prompt is screened again. The clip run's own compliance check still runs: it also
judges the lines together (contradictions), which no single sentence can show.
"""
from .agents import AgentFailed, ComplianceAgent
from .agents.compliance import ComplianceInput, LlmFinding, ReviewShot
from .contracts import Product
from .storage.artifacts import content_hash

LINES_PER_CALL = 40


def _key(product: Product, text: str) -> str:
    return "screen-" + content_hash({"product": product.model_dump(mode="json"), "text": text,
                                     "prompt": ComplianceAgent().prompt.ref})


def known(store, product: Product, texts: list[str]) -> dict[str, list[LlmFinding]]:
    """The cached verdicts for these texts (texts never screened are left out)."""
    out = {}
    for t in dict.fromkeys(texts):
        hit = store.get_cached(_key(product, t))
        if hit is not None:
            out[t] = [LlmFinding.model_validate(f) for f in hit["findings"]]
    return out


def screen(models, store, product: Product, texts: list[str], concurrency: int = 6) -> dict[str, list[LlmFinding]]:
    """Verdicts for all these texts: cached ones as they are, the rest screened now (several calls of
    LINES_PER_CALL sentences side by side). A failed call leaves its texts out, to be screened later."""
    out = known(store, product, texts)
    todo = [t for t in dict.fromkeys(texts) if t not in out]
    chunks = [todo[i:i + LINES_PER_CALL] for i in range(0, len(todo), LINES_PER_CALL)]
    inputs = [ComplianceInput(product=product, plan_version=0, shots=[
        ReviewShot(seq=n, purpose="selling_point", line=t, caption=t) for n, t in enumerate(chunk, 1)])
        for chunk in chunks]
    for chunk, result in zip(chunks, ComplianceAgent().run_many(inputs, models, store, concurrency), strict=True):
        if isinstance(result, AgentFailed):
            continue
        found: dict[str, list[LlmFinding]] = {t: [] for t in chunk}
        for f in result.output.findings:
            if not 1 <= f.seq <= len(chunk):  # a line number that wasn't sent (F-02): drop it, keep the batch
                continue
            found[chunk[f.seq - 1]].append(f)
        for t, fs in found.items():
            store.put_cached(_key(product, t), {"findings": [f.model_dump(mode="json") for f in fs]})
        out |= found
    return out


def risky(findings: list[LlmFinding]) -> str:
    """A short label for the picker when a sentence has a must-fix finding, else ''."""
    fix = [f for f in findings if f.severity == "fix"]
    return {"exaggeration": "夸大", "medical": "医疗暗示", "comparison": "拉踩", "pushy": "催促",
            "mismatch": "与资料不符"}.get(fix[0].kind, "审核风险") if fix else ""
