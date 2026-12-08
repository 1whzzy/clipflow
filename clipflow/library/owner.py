"""Whose talk is it: one stretch of a replay filed under several products.

Ingestion locates each product on its own, from what she says, so a stretch where she sells one piece is often filed
under look-alikes too (2026-12-03: 89% of 风声若梦's sentences, 53% of 红蔷迷梦's, 49% of 平川漫叙's were also another
product's; the four products filed cleanly were the four whose videos passed). A video made from another product's
words fails everything after it.

What decides is the picture: ingestion also judged, product by product, whether each sentence's frames show that
product (`picture`: good / ok / bad). Over the stretch around a shared sentence, the product seen best keeps it. The
words would not do: the recognizer spells 莱赛尔 as 来塞尔, and the sheets' features (「连帽设计」) are rarely said as
written. No model, nothing measured again.
"""
AROUND_MS = 30_000  # the stretch around a shared sentence that is judged
SAME_MS = 1500  # two filings this close are the same sentence
SEEN = {"good": 2, "ok": 1}  # anything else: not seen


def own_rows(product: str, rows: list[dict], filed: list[dict]) -> list[dict]:
    """`rows` (the product's sentences in one replay) without those another product is seen better in. A tie, or a
    stretch where no product is seen, stays (no worse than before)."""
    others = [f for f in filed if f["product"] != product]
    if not others:
        return rows

    def seen(p: str, at: int) -> int:
        return sum(SEEN.get(f["picture"], 0) for f in filed if f["product"] == p and abs(f["start_ms"] - at) <= AROUND_MS)

    out = []
    for r in rows:
        rivals = {f["product"] for f in others if abs(f["start_ms"] - r["start_ms"]) <= SAME_MS}
        mine = seen(product, r["start_ms"]) if rivals else 0
        if not rivals or all(seen(p, r["start_ms"]) <= mine for p in rivals):
            out.append(r)
    return out
