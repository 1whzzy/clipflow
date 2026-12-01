"""The knowledge base: index documents and search them (retrieval for RAG).

Search is hybrid. Each query runs two searches over the same filtered documents:
  - by meaning: the query's e5 vector against the documents' (pgvector, cosine, HNSW index)
  - by wording: trigram word similarity (pg_trgm), which catches exact terms the vector blurs
    (款名, 链接号, "三角区")
and merges the two rankings with reciprocal rank fusion (RRF, k = 60): a document near the top of
either list ranks high, one near the top of both ranks highest. Filters (product, topic, category,
hook type, stands on its own) are applied inside both searches, so they never cost recall.

Near-duplicates (the same video recorded twice, the same line said again) are shown once. Each hit
carries its cosine similarity, so a caller can tell a close match from the nearest of nothing good.

Indexing is incremental: only rows without a vector, or with a vector from another model, are
embedded. Re-importing the reference libraries keeps vectors whose text didn't change.
"""
from dataclasses import dataclass
from typing import Literal

from psycopg.types.json import Jsonb

from .embed import Embedder, to_pg

Kind = Literal["sentence", "case"]
RRF_K = 60
POOL = 50  # candidates per search before fusing


@dataclass
class Hit:
    kind: Kind
    id: str
    text: str
    score: float  # RRF
    meaning: int | None  # rank in the meaning search (1 = best), None = not in its top POOL
    wording: int | None
    row: dict
    similarity: float | None = None  # cosine similarity to the query (e5: ~0.80 unrelated, 0.87+ close)


class KnowledgeBase:
    def __init__(self, pool, embedder: Embedder):
        self.pool, self.embedder = pool, embedder

    # ---- indexing ---------------------------------------------------------------------------------

    def index(self, batch: int = 256) -> dict[str, int]:
        """Embed every sentence and case that has no vector from this model yet."""
        done = {}
        for table, col in (("sentences", "text"), ("cases", "body")):
            n = 0
            while True:
                with self.pool.connection() as conn:
                    rows = conn.execute(
                        f"SELECT id, {col} AS t FROM {table} WHERE embedding IS NULL OR embedded_by IS DISTINCT FROM %s "
                        f"ORDER BY id LIMIT %s", (self.embedder.name, batch)).fetchall()
                if not rows:
                    break
                vectors = self.embedder.embed([r["t"] for r in rows], "passage")
                with self.pool.connection() as conn:
                    for r, v in zip(rows, vectors, strict=True):
                        conn.execute(f"UPDATE {table} SET embedding = %s::vector, embedded_by = %s WHERE id = %s",
                                     (to_pg(v), self.embedder.name, r["id"]))
                n += len(rows)
            done[table] = n
        return done

    def import_cases(self, rows: list[dict]) -> dict[str, int]:
        """Replace the reference libraries with `rows` (cases.load_all). A row whose text is unchanged
        keeps its vector; rows no longer in the files are removed."""
        with self.pool.connection() as conn:
            old = {r["id"]: r["body"] for r in conn.execute("SELECT id, body FROM cases").fetchall()}
            for r in rows:
                conn.execute(
                    """INSERT INTO cases (id, source, product, category, hook_type, hook_type_raw, hook_text, script,
                                          selling_points, scene, pain_point, anchor, gmv, published_at, url, shots, body)
                       VALUES (%(id)s, %(source)s, %(product)s, %(category)s, %(hook_type)s, %(hook_type_raw)s,
                               %(hook_text)s, %(script)s, %(sp)s, %(scene)s, %(pain_point)s, %(anchor)s, %(gmv)s,
                               %(published_at)s, %(url)s, %(shots)s, %(body)s)
                       ON CONFLICT (id) DO UPDATE SET source = excluded.source, product = excluded.product,
                           category = excluded.category, hook_type = excluded.hook_type,
                           hook_type_raw = excluded.hook_type_raw, hook_text = excluded.hook_text,
                           script = excluded.script, selling_points = excluded.selling_points,
                           scene = excluded.scene, pain_point = excluded.pain_point, anchor = excluded.anchor,
                           gmv = excluded.gmv, published_at = excluded.published_at, url = excluded.url,
                           shots = excluded.shots, body = excluded.body, imported_at = now(),
                           embedding = CASE WHEN cases.body = excluded.body THEN cases.embedding END,
                           embedded_by = CASE WHEN cases.body = excluded.body THEN cases.embedded_by END""",
                    {**r, "sp": Jsonb(r["selling_points"])})
            gone = sorted(set(old) - {r["id"] for r in rows})
            if gone:
                conn.execute("DELETE FROM cases WHERE id = ANY(%s)", (gone,))
        return {"imported": len(rows), "new": len({r["id"] for r in rows} - set(old)), "removed": len(gone)}

    # ---- search -----------------------------------------------------------------------------------

    def search(self, query: str, kind: Kind = "sentence", k: int = 10, product: str | None = None,
               topic: str | None = None, complete: bool = False, category: str | None = None,
               hook_type: str | None = None, on_screen: bool = False, usage: str | None = None,
               include_unusable: bool = False) -> list[Hit]:
        """The `k` best documents of one kind for `query`, best first. Sentences: `on_screen` only those
        whose picture can be shown (good or ok); `usage` only as_is / voice_only ones; sentences judged
        unusable (usage skip: half a sentence, price or live-room talk …) are left out unless
        `include_unusable`. Among equally relevant ones, clean narration comes first."""
        if kind == "sentence":
            table, col = "sentences x JOIN assets a ON a.id = x.asset_id", "x.text"
            where = ["a.status = 'processed'"]
            if product:
                where.append("x.product = %(product)s")
            if topic:
                where.append("x.topic = %(topic)s")
            if complete:
                where.append("x.complete")
            if on_screen:
                where.append("x.picture IN ('good', 'ok')")
            if usage:
                where.append("x.usage = %(usage)s")
            elif not include_unusable:
                where.append("x.usage <> 'skip'")
            cols = ("x.id, x.text, x.product, x.topic, x.complete, x.picture, x.start_ms, x.end_ms, x.asset_id, a.path, "
                    "x.voice, x.usage, x.voice_issues, x.picture_issues")
            vec = "x.embedding"
        else:
            table, col = "cases x", "x.body"
            where = []
            if category:
                where.append("x.category = %(category)s")
            if hook_type:
                where.append("x.hook_type = %(hook_type)s")
            if product:
                where.append("x.product = %(product)s")
            cols = ("x.id, x.body AS text, x.product, x.category, x.hook_type, x.hook_text, x.selling_points, x.gmv, "
                    "x.url, x.source")
            vec = "x.embedding"
        filt = " AND ".join(where) or "true"
        params = {"product": product, "topic": topic, "category": category, "hook_type": hook_type,
                  "usage": usage, "q": query, "n": POOL}
        qv = to_pg(self.embedder.embed([query], "query")[0])
        with self.pool.connection() as conn:
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")  # filters don't starve the index
            meaning = conn.execute(
                f"SELECT {cols}, 1 - ({vec} <=> %(qv)s::vector) AS sim FROM {table} WHERE {filt} AND {vec} IS NOT NULL "
                f"ORDER BY {vec} <=> %(qv)s::vector LIMIT %(n)s", {**params, "qv": qv}).fetchall()
            wording = conn.execute(
                f"SELECT {cols}, word_similarity(%(q)s, {col}) AS ws FROM {table} WHERE {filt} "
                f"AND word_similarity(%(q)s, {col}) > 0.2 ORDER BY ws DESC LIMIT %(n)s", params).fetchall()
        hits = fuse(kind, meaning, wording, k * 2)
        if kind == "sentence":  # clean narration first among comparable hits (a small, stable nudge)
            bonus = {"good": 1.0, "usable": 0.85, "unknown": 0.85, "poor": 0.6}
            hits.sort(key=lambda h: -h.score * bonus.get(h.row.get("voice"), 0.85))
        return hits[:k]


def fuse(kind: Kind, meaning: list[dict], wording: list[dict], k: int) -> list[Hit]:
    """Reciprocal rank fusion of two ranked lists."""
    hits: dict[str, Hit] = {}
    for name, rows in (("meaning", meaning), ("wording", wording)):
        for rank, r in enumerate(rows, 1):
            h = hits.get(r["id"])
            if h is None:
                row = {key: v for key, v in r.items() if key not in ("ws", "sim")}
                h = hits[r["id"]] = Hit(kind, r["id"], r["text"], 0.0, None, None, row)
            h.score += 1 / (RRF_K + rank)
            setattr(h, name, rank)
            if "sim" in r:
                h.similarity = float(r["sim"])
    out, seen = [], set()
    for h in sorted(hits.values(), key=lambda h: -h.score):
        key = _dedupe_key(h)
        if key in seen:  # the same video recorded twice, or the anchor saying the same line again
            continue
        seen.add(key)
        out.append(h)
        if len(out) == k:
            break
    return out


def _dedupe_key(h: Hit) -> str:
    text = h.row.get("hook_text") or h.text
    # by wording alone: both libraries often record the same video, under different product names
    return "".join(c for c in text if c.isalnum())[4:20] or h.id
