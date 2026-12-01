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
        hits = self.kb.search(query, kind="case", k=k, category=cat or None)
        return [{"case_id": f"case:{h.id}", "hook_type": h.row["hook_type"],
                 "summary": _summary(h.row)} for h in hits]

    def hooks(self, category: str, query: str, hook_style: str = "any", k: int = 5) -> list[dict]:
        """The category's openings closest to `query` (the product and its points), best-selling first."""
        cat = self._category(category)
        hits = self.kb.search(query, kind="case", k=k * 3, category=cat or None)
        rows = sorted((h.row for h in hits), key=lambda r: -(float(r["gmv"]) if r["gmv"] is not None else 0))
        out = []
        for r in rows:
            if r["hook_text"] and all(r["hook_text"] != o["text"] for o in out):
                out.append({"case_id": f"case:{r['id']}", "hook_type": r["hook_type"], "text": r["hook_text"][:120],
                            "gmv": float(r["gmv"]) if r["gmv"] is not None else None})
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
