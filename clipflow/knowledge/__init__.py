"""The knowledge base (RAG): what anchors said about our products, sentence by sentence, and the team's
reference libraries of top videos, searchable by meaning and by wording.

    python -m clipflow.knowledge import          # (re)import the two reference libraries (.xlsx)
    python -m clipflow.knowledge index           # embed whatever has no vector yet (GPU)
    python -m clipflow.knowledge search "显瘦不卡裆" --product 温润素言
    python -m clipflow.knowledge search "开头怎么抓人" --cases --category 裤子
    python -m clipflow.knowledge stats

Retrieval feeds generation in a clip run:
  - 卖点匹配 gets the most similar top videos of the same category as evidence (`similar`), and may cite them
  - 脚本生成 (slice mode) gets the best-selling openings of the category as style references (`hooks`)

Tables live in the library schema (migration 004); `base.py` searches, `cases.py` reads the .xlsx
exports, `embed.py` runs the embedding model.
"""
from .base import Hit, KnowledgeBase
from .embed import E5Embedder, Embedder, HashEmbedder

__all__ = ["E5Embedder", "Embedder", "HashEmbedder", "Hit", "KnowledgeBase", "KnowledgeCases", "open_knowledge"]


class KnowledgeCases:
    """Clipflow's CaseLibrary (workers/base.py), backed by the knowledge base."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self._categories: set[str] | None = None

    def _category(self, product_category: str) -> str:
        from .cases import category_of

        if self._categories is None:
            with self.kb.pool.connection() as conn:
                self._categories = {r["category"] for r in conn.execute("SELECT DISTINCT category FROM cases")}
        return category_of(product_category, self._categories)

    def warm(self) -> None:
        """Load the embedding model and the category list before the first run needs them."""
        getattr(self.kb.embedder, "warm", lambda: None)()
        self._category("")

    def similar(self, category, price, focus=(), hook_style="any", k=3):
        cat = self._category(category)
        query = "，".join([*focus, cat]) if focus else f"{cat} 卖点"
        hits = relevant(self.kb.search(query, kind="case", k=k * 4, category=cat or None))
        return [{"case_id": f"case:{h.id}", "hook_type": h.row["hook_type"],
                 "summary": _summary(h.row)} for h in distinct(hits, k)]

    def hooks(self, category: str, query: str, hook_style: str = "any", k: int = 5) -> list[dict]:
        """The category's openings closest to `query` (what the product is and its points): the relevant ones first,
        sales only among equally relevant ones, and no two alike. 2026-12-04: sorted by sales alone, a lace base
        layer got four copies of one summer cardigan's 「这件衣服巨贵无比，我原样花了我1300块钱」."""
        cat = self._category(category)
        hits = relevant(self.kb.search(query, kind="case", k=k * 4, category=cat or None))
        hits = [h for h in hits if h.row["hook_text"]]
        return [{"case_id": f"case:{h.id}", "hook_type": h.row["hook_type"], "text": h.row["hook_text"][:120],
                 "gmv": float(h.row["gmv"]) if h.row["gmv"] is not None else None}
                for h in distinct(hits, k, key=lambda h: h.row["hook_text"])]


CLOSE = 0.02  # of the best match's similarity: hits further below it are about something else (e5: ~0.80 unrelated)
SAME_RUN = 10  # characters two openings share when one is the other reworded
SALES_WEIGHT = 0.004  # per tenfold sales: a nudge among equally relevant hits, never above a closer one


def relevant(hits: list) -> list:
    """The hits within CLOSE of the best one, by similarity with a small nudge for sales."""
    import math

    sims = [h.similarity for h in hits if h.similarity is not None]
    if not sims:
        return hits
    best = max(sims)

    def score(h):
        gmv = float(h.row.get("gmv") or 0)
        return (h.similarity or 0) + SALES_WEIGHT * math.log10(1 + gmv)

    return sorted((h for h in hits if h.similarity is None or h.similarity >= best - CLOSE), key=lambda h: -score(h))


def distinct(hits: list, k: int, key=lambda h: h.row.get("hook_text") or h.text) -> list:
    """Up to `k` hits, none nearly the same as one kept (the same opening reused across videos, a word changed)."""
    from difflib import SequenceMatcher

    def alike(a: str, b: str) -> bool:  # a run of SAME_RUN characters in common: the same line, reworded around it
        m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
        return m.size >= SAME_RUN

    out: list = []
    for h in hits:
        text = key(h) or ""
        if any(alike(text, key(o) or "") for o in out):
            continue
        out.append(h)
        if len(out) == k:
            break
    return out


def _summary(r: dict) -> str:
    points = "、".join(r["selling_points"] or [])
    gmv = f"，成交 {float(r['gmv']):,.0f}" if r["gmv"] is not None else ""
    return f"{r['category']}｜{r['hook_type'] or '未标'}开头：{r['hook_text'][:80]}" + (f"｜卖点：{points}" if points else "") + gmv


def open_knowledge(settings, embedder: Embedder | None = None) -> KnowledgeBase:
    from foundation import db

    from ..library import MIGRATIONS, library_schema

    pool = db.open_pool(settings.database_url, library_schema(), max_size=4)
    db.check(pool, MIGRATIONS)
    return KnowledgeBase(pool, embedder or E5Embedder())
