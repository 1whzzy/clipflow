"""The material library's tables (migrations/), and the one place that writes and reads them.

Writes come only from the `ingest` workflow, one file at a time: `publish` replaces what an earlier
ingestion of the same file said about the same products, in one transaction, so running it twice
(a retry, a re-scan) leaves the same rows.
"""
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from psycopg.types.json import Jsonb

MIGRATIONS = sorted(Path(__file__).with_name("migrations").glob("[0-9][0-9][0-9]_*.sql"))
# A selling stretch whose pictures mostly show another item: quality 'bad' on a sell_block (ingest.shows_other_item).
# Found by what she says, a stretch about a look-alike (a grey V-neck pullover for a grey V-neck cardigan) was filed under
# the wrong product, and its words went into that product's videos (亦安时予, 2026-12-04). Its rows stay, so a person
# can confirm it after all (a confirmed stretch is always used); its sentences are no knowledge of this product.
NOT_OTHER_ITEM = "NOT (s.kind = 'sell_block' AND coalesce(s.quality, '') = 'bad' AND NOT coalesce(s.confirmed, false))"


class SentenceRow(BaseModel):
    """One sentence of a selling stretch, about the product (the others are not kept)."""

    model_config = ConfigDict(extra="forbid")
    start_ms: int
    end_ms: int
    text: str
    topic: str
    complete: bool
    words: list[dict] | None = None
    picture: Literal["good", "ok", "bad", "unknown"] = "unknown"  # on screen as is / with care / voice only
    picture_note: str = ""
    picture_frame: str | None = None
    # judged separately (migration 006, library/assess.py)
    voice: Literal["good", "usable", "poor", "unknown"] = "unknown"
    voice_issues: list[dict] = []
    picture_issues: list[dict] = []
    usage: Literal["as_is", "voice_only", "skip", "unknown"] = "unknown"
    speech_rate: float | None = None
    loudness_db: float | None = None
    away_ms: int | None = None
    pause_before_ms: int | None = None  # the anchor's pause before / after the sentence (voice model)
    pause_after_ms: int | None = None
    assessed: int = 0


class Segment(BaseModel):
    """A stretch of a file, for one product."""

    model_config = ConfigDict(extra="forbid")
    product: str
    kind: Literal["sell_block", "shot"]
    start_ms: int
    end_ms: int
    shot_type: str | None = None
    color: str | None = None
    quality: Literal["good", "ok", "bad"] | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    evidence: list[str] = []
    text: str = ""
    frames: list[dict] = []
    confirmed: bool = False
    confirmed_by: str = ""
    sentences: list[SentenceRow] = []  # sell_block, once split: the sentences about the product
    skipped: int | None = None  # how many sentences were about something else (None = not split)

    @model_validator(mode="after")
    def _ordered(self):
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ValueError(f"bad range {self.start_ms}–{self.end_ms} ms")
        return self


class AssetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    kind: Literal["replay", "footage"]
    bytes: int | None = None
    mtime: float | None = None
    duration_ms: int | None = None
    product: str | None = None
    color: str | None = None


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class LibraryStore:
    def __init__(self, pool):
        self.pool = pool

    @classmethod
    def open(cls, url: str, schema: str = "library") -> LibraryStore:
        from foundation import db

        pool = db.open_pool(url, schema, max_size=4)
        db.check(pool, MIGRATIONS)
        return cls(pool)

    # ---- writes (the ingest workflow) ----------------------------------------------------------

    def publish(self, asset: AssetIn, segments: list[Segment], products: list[str], task_id: str,
                by: str = "", status: Literal["processed", "rejected"] = "processed") -> str:
        """Record the file and what was found in it for `products`, replacing an earlier ingestion's
        segments for those products. Returns the asset's id."""
        assert all(s.product in products for s in segments), "a segment for a product that wasn't processed"
        with self.pool.connection() as conn:
            row = conn.execute(
                """INSERT INTO assets (id, path, kind, bytes, mtime, duration_ms, product, color, status, task_id,
                                       processed_by, processed_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                   ON CONFLICT (path) DO UPDATE SET kind = excluded.kind, bytes = excluded.bytes,
                       mtime = excluded.mtime, duration_ms = excluded.duration_ms, product = excluded.product,
                       color = excluded.color, status = excluded.status, task_id = excluded.task_id,
                       processed_by = excluded.processed_by, processed_at = now()
                   RETURNING id""",
                (new_id("as"), asset.path, asset.kind, asset.bytes, asset.mtime, asset.duration_ms, asset.product,
                 asset.color, status, task_id, by)).fetchone()
            asset_id = row["id"]
            conn.execute("DELETE FROM segments WHERE asset_id = %s AND product = ANY(%s)", (asset_id, products))
            for s in segments:
                seg_id = new_id("seg")
                conn.execute(
                    """INSERT INTO segments (id, asset_id, product, kind, start_ms, end_ms, shot_type, color, quality,
                                             confidence, evidence, text, frames, confirmed, confirmed_by, task_id,
                                             sentences_skipped)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (seg_id, asset_id, s.product, s.kind, s.start_ms, s.end_ms, s.shot_type, s.color,
                     s.quality, s.confidence, Jsonb(s.evidence), s.text, Jsonb(s.frames), s.confirmed,
                     s.confirmed_by, task_id, s.skipped))
                self._insert_sentences(conn, seg_id, asset_id, s.product, s.sentences, task_id)
            return asset_id

    def set_sentences(self, segment_id: str, sentences: list[SentenceRow], skipped: int, task_id: str) -> None:
        """Replace one segment's sentences (the backfill for files ingested before sentences existed)."""
        with self.pool.connection() as conn:
            seg = conn.execute("SELECT asset_id, product FROM segments WHERE id = %s FOR UPDATE",
                               (segment_id,)).fetchone()
            if seg is None:
                raise KeyError(segment_id)
            conn.execute("DELETE FROM sentences WHERE segment_id = %s", (segment_id,))
            conn.execute("UPDATE segments SET sentences_skipped = %s WHERE id = %s", (skipped, segment_id))
            self._insert_sentences(conn, segment_id, seg["asset_id"], seg["product"], sentences, task_id)

    def set_description(self, segment_id: str, parts: list[str], note: str) -> None:
        """A product clip's parts in view (`evidence`) and a short note (`text`), from 素材细节标注 (agents/parts.py)."""
        with self.pool.connection() as conn:
            conn.execute("UPDATE segments SET evidence = %s, text = %s WHERE id = %s", (Jsonb(parts), note, segment_id))

    def set_quality(self, segment_id: str, quality: str | None) -> None:
        """One segment's quality; on a sell_block, 'bad' = its pictures mostly show another item (NOT_OTHER_ITEM)."""
        with self.pool.connection() as conn:
            conn.execute("UPDATE segments SET quality = %s WHERE id = %s", (quality, segment_id))

    def filed_files(self) -> list[dict]:
        """Every filed, pending or missing file: {id, path, status, bytes, mtime}. For the watcher: is a file
        already filed as it is now, and do filed files still exist?"""
        with self.pool.connection() as conn:
            return conn.execute("SELECT id, path, status, bytes, mtime FROM assets "
                                "WHERE status IN ('processed', 'missing', 'pending')").fetchall()

    def set_presence(self, asset_ids: list[str], present: bool) -> int:
        """processed ↔ missing. Returns how many changed."""
        if not asset_ids:
            return 0
        old, new = ("missing", "processed") if present else ("processed", "missing")
        with self.pool.connection() as conn:
            return conn.execute("UPDATE assets SET status = %s WHERE id = ANY(%s) AND status = %s",
                                (new, asset_ids, old)).rowcount

    def set_assessment(self, sentence_id: str, a: dict) -> None:
        """Store one sentence's assessment (the backfill: library/assess.py)."""
        with self.pool.connection() as conn:
            conn.execute(
                """UPDATE sentences SET voice = %s, voice_issues = %s, picture_issues = %s, usage = %s,
                          speech_rate = %s, loudness_db = %s, away_ms = %s, assessed = %s, pause_before_ms = %s,
                          pause_after_ms = %s WHERE id = %s""",
                (a["voice"], Jsonb(a["voice_issues"]), Jsonb(a["picture_issues"]), a["usage"], a["speech_rate"],
                 a["loudness_db"], a["away_ms"], a["assessed"], a.get("pause_before_ms"), a.get("pause_after_ms"),
                 sentence_id))

    def unassessed(self, version: int) -> list[dict]:
        """Sentences assessed with older rules than `version`, with their file: the backfill's work list."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT x.id, x.start_ms, x.end_ms, x.text, x.complete, x.words, x.picture, x.picture_note,
                          x.product, a.path
                   FROM sentences x JOIN assets a ON a.id = x.asset_id
                   WHERE x.assessed < %s ORDER BY a.path, x.start_ms""", (version,)).fetchall()

    @staticmethod
    def _insert_sentences(conn, segment_id, asset_id, product, sentences, task_id):
        for n, x in enumerate(sentences):
            conn.execute(
                """INSERT INTO sentences (id, segment_id, asset_id, product, n, start_ms, end_ms, text, topic,
                                          complete, words, task_id, picture, picture_note, picture_frame,
                                          voice, voice_issues, picture_issues, usage, speech_rate, loudness_db,
                                          away_ms, assessed, pause_before_ms, pause_after_ms)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                           %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (new_id("sen"), segment_id, asset_id, product, n, x.start_ms, max(x.end_ms, x.start_ms + 1),
                 x.text, x.topic, x.complete, Jsonb(x.words) if x.words is not None else None, task_id,
                 x.picture, x.picture_note, x.picture_frame, x.voice, Jsonb(x.voice_issues),
                 Jsonb(x.picture_issues), x.usage, x.speech_rate, x.loudness_db, x.away_ms, x.assessed,
                 x.pause_before_ms, x.pause_after_ms))

    def register(self, asset: AssetIn, task_id: str) -> str:
        """Make the file known (status `pending` if it is new) without touching what an earlier
        ingestion filed, so it can be played while a person reviews it. Returns its id."""
        with self.pool.connection() as conn:
            return conn.execute(
                """INSERT INTO assets (id, path, kind, bytes, mtime, duration_ms, product, color, status, task_id)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
                   ON CONFLICT (path) DO UPDATE SET path = excluded.path
                   RETURNING id""",
                (new_id("as"), asset.path, asset.kind, asset.bytes, asset.mtime, asset.duration_ms, asset.product,
                 asset.color, task_id)).fetchone()["id"]

    # ---- reads -----------------------------------------------------------------------------------

    def products(self) -> list[dict]:
        """Every product with something in the library, and how much."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT product,
                          count(*) FILTER (WHERE kind = 'sell_block') AS sell_blocks,
                          count(*) FILTER (WHERE kind = 'shot') AS shots,
                          count(DISTINCT asset_id) AS files,
                          (SELECT count(*) FROM sentences x WHERE x.product = segments.product) AS sentences
                   FROM segments GROUP BY product ORDER BY product""").fetchall()

    def segments(self, product: str, kind: str | None = None, asset_path: str | None = None,
                 confirmed_only: bool = False, limit: int = 500) -> list[dict]:
        """A product's segments with their file, best first: confirmed, then good quality, then longer."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT s.*, a.path, a.kind AS asset_kind, a.duration_ms AS asset_duration_ms,
                          a.processed_at
                   FROM segments s JOIN assets a ON a.id = s.asset_id
                   WHERE s.product = %(p)s AND a.status = 'processed'
                     AND (%(k)s::text IS NULL OR s.kind = %(k)s)
                     AND (%(path)s::text IS NULL OR a.path = %(path)s)
                     AND (NOT %(c)s OR s.confirmed)
                   ORDER BY s.confirmed DESC, (s.quality = 'good') DESC NULLS LAST,
                            a.processed_at DESC, a.path, s.start_ms
                   LIMIT %(n)s""",
                {"p": product, "k": kind, "path": asset_path, "c": confirmed_only, "n": limit}).fetchall()

    def sentences(self, product: str, topic: str | None = None, complete_only: bool = False,
                  confirmed_only: bool = False, limit: int = 1000, *, asset_path: str | None = None) -> list[dict]:
        """A product's sentences, with their file: by file (newest first), then in the order spoken."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT x.id, x.segment_id, x.asset_id, x.product, x.n, x.start_ms, x.end_ms, x.text, x.topic,
                          x.complete, x.words IS NOT NULL AS has_words, x.picture, x.picture_note, a.path,
                          s.confirmed, x.voice, x.voice_issues, x.picture_issues, x.usage, x.speech_rate,
                          x.loudness_db, x.away_ms, x.pause_before_ms, x.pause_after_ms
                   FROM sentences x JOIN segments s ON s.id = x.segment_id JOIN assets a ON a.id = x.asset_id
                   WHERE x.product = %(p)s AND a.status = 'processed' AND """ + NOT_OTHER_ITEM + """
                     AND (%(t)s::text IS NULL OR x.topic = %(t)s)
                     AND (%(path)s::text IS NULL OR a.path = %(path)s)
                     AND (NOT %(c)s OR x.complete) AND (NOT %(cf)s OR s.confirmed)
                   ORDER BY a.processed_at DESC, a.path, x.start_ms
                   LIMIT %(n)s""",
                {"p": product, "t": topic, "path": asset_path, "c": complete_only, "cf": confirmed_only,
                 "n": limit}).fetchall()

    def filed_at(self, asset_path: str) -> list[dict]:
        """Every product's sentences in one replay (product, start_ms, end_ms, picture): which stretches were filed
        under more than one product, and how well each product is seen there (clipflow/library/owner.py)."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT x.product, x.start_ms, x.end_ms, x.picture
                   FROM sentences x JOIN segments s ON s.id = x.segment_id JOIN assets a ON a.id = x.asset_id
                   WHERE a.path = %s AND a.status = 'processed' AND """ + NOT_OTHER_ITEM + """ ORDER BY x.start_ms""",
                (asset_path,)).fetchall()

    def richest_replays(self, product: str) -> list[str]:
        """Replay paths by how much usable knowledge they hold for `product`: sentences that stand on
        their own, weighted by picture (good 3, ok 2, voice only 1)."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                """SELECT a.path, sum(CASE x.picture WHEN 'good' THEN 3 WHEN 'ok' THEN 2 ELSE 1 END) AS score
                   FROM sentences x JOIN segments s ON s.id = x.segment_id JOIN assets a ON a.id = x.asset_id
                   WHERE x.product = %s AND x.complete AND a.status = 'processed' AND """ + NOT_OTHER_ITEM + """
                   GROUP BY a.path ORDER BY score DESC, a.path""", (product,)).fetchall()
        return [r["path"] for r in rows]

    def unsplit_blocks(self) -> list[dict]:
        """Processed replays' selling stretches that have no sentences yet (ingested before migration 003)."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT s.id, s.product, s.start_ms, s.end_ms, a.path
                   FROM segments s JOIN assets a ON a.id = s.asset_id
                   WHERE s.kind = 'sell_block' AND a.status = 'processed' AND s.sentences_skipped IS NULL
                   ORDER BY a.path, s.start_ms""").fetchall()

    def assets(self, kind: str | None = None, product: str | None = None, limit: int = 200) -> list[dict]:
        """Registered files (newest first), each with how many segments it holds for `product`. The new
        clip form lists replays from here, so a person picks a file the system already knows."""
        with self.pool.connection() as conn:
            return conn.execute(
                """SELECT a.id, a.path, a.kind, a.duration_ms, a.status, a.product, a.color, a.processed_at,
                          count(s.id) FILTER (WHERE %(p)s::text IS NULL OR s.product = %(p)s) AS segments
                   FROM assets a LEFT JOIN segments s ON s.asset_id = a.id
                   WHERE a.status <> 'rejected' AND (%(k)s::text IS NULL OR a.kind = %(k)s)
                   GROUP BY a.id
                   ORDER BY (count(s.id) FILTER (WHERE s.product = %(p)s)) DESC, a.processed_at DESC
                   LIMIT %(n)s""", {"k": kind, "p": product, "n": limit}).fetchall()

    def asset(self, asset_id: str) -> dict | None:
        with self.pool.connection() as conn:
            return conn.execute("SELECT * FROM assets WHERE id = %s", (asset_id,)).fetchone()

    def segment(self, segment_id: str) -> dict | None:
        with self.pool.connection() as conn:
            return conn.execute("SELECT * FROM segments WHERE id = %s", (segment_id,)).fetchone()

    def asset_by_path(self, path: str) -> dict | None:
        with self.pool.connection() as conn:
            return conn.execute("SELECT * FROM assets WHERE path = %s", (path,)).fetchone()
