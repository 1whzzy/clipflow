"""Nodes 1–2: intake and route_mode."""
from langgraph.runtime import Runtime

from ..contracts import RunRequest
from ..graph.context import RunContext
from ..graph.state import RunState
from ._util import request
from .slice import _filed_sentences, least_used_first, thin_last


MAX_REPLAYS = 4
MIN_SENTENCES = 60  # sentences about the product, in all its replays, a finished video needs
# 2026-12-03, the 14 products: those with 76+ gave videos; 樱云叙 (39), 浅川无声 (17), 浅野来信 (10) gave 2-7 s ones with
# nothing to say: she only names them in passing. They stop here, before any paid call, and say what is missing.


def enough_talk(ctx: RunContext, product: str, replays: list) -> str | None:
    """Why the replays can't make a video of this product (too little said about it), or None. Unknown (no knowledge
    base): None, the run finds out itself."""
    if getattr(ctx.library, "sentences", None) is None:
        return None
    try:  # its own: a stretch filed under a look-alike she is seen in doesn't count (clipflow/library/owner.py)
        n = sum(len(_filed_sentences(ctx, product, r.asset_id)) for r in replays)
    except Exception:  # noqa: BLE001
        return None
    if n == 0 or n >= MIN_SENTENCES:  # 0: the knowledge base hasn't read these replays yet (just ingested)
        return None
    return (f"直播回放里讲「{product}」的话太少（{n} 句，至少要 {MIN_SENTENCES} 句），剪不出完整的成片："
            f"请补一场主播专门讲这件的回放，或改用素材模式")


class IntakeError(ValueError):
    """The job can't start: bad input, unknown product, or no footage. Returned to the caller (40001)."""


def intake(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """1. Validate the request before anything costs money, and complete it:
    - product_id only → load the product sheet from the catalog;
    - slice job without a replay → use the replays ingestion linked to the product.
    The stored request is always complete, so later nodes never resolve anything themselves."""
    ctx = runtime.context
    req = RunRequest.model_validate(state["input"])
    if req.product is None:
        try:
            req = req.model_copy(update={"product": ctx.catalog.get(req.product_id)})
        except KeyError:
            raise IntakeError(f"unknown product {req.product_id!r}: no product sheet in the catalog") from None
    if req.mode == "slice" and not req.source_videos:
        linked = ctx.library.replays_for(req.product.name)
        if not linked:
            raise IntakeError(f"slice mode: no replay given and none linked to {req.product.name!r} by ingestion")
        talk = enough_talk(ctx, req.product.name, linked)
        if talk is not None:
            raise IntakeError(talk)
        linked = linked[:MAX_REPLAYS]  # the richest; then which of them first
        if req.options.different:
            linked = least_used_first(ctx, req.product.name, linked)
        linked = thin_last(ctx, req.product.name, linked)
        req = req.model_copy(update={"source_videos": linked})  # the first; the next ones if it falls short
    if req.mode == "material" and not (req.product_shots or ctx.library.find(req.product.name, req.product.colors,
                                                                              None, 1)):
        raise IntakeError(f"material mode: no product footage for {req.product.name!r}")
    return {"run_id": req.run_id, "mode": req.mode, "request": ctx.store.put("request", req),
            "status": "running", "phase": "plan", "review_round": 0, "qc_round": 0, "video_round": 0}


def route_mode(state: RunState, runtime: Runtime[RunContext]) -> dict:
    """2. Record what this run is missing before the mode-specific part starts. The branch itself is
    the conditional edge `routing.after_route`."""
    ctx = runtime.context
    req = request(ctx, state)
    flags = []
    rule_id, _ = ctx.rules.priority_for(req.product)
    if rule_id.endswith("其他"):
        flags.append(f"no_category_rule:{req.product.category}")  # spec 2.1 issue 5: rules still missing
    if not req.product.price_verified:
        flags.append("price_unverified")  # the video may not state the price
    return {"flags": flags}
