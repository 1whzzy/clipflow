"""The material library's API for the workbench's 素材库 page, served at /api/v1/library/ by the
platform (foundation/registry.py MODULES).

    GET /products                 products with something in the library (plus catalog products without)
    GET /segments?product=…       recall: a product's segments, each with its file and time range
    GET /sentences?product=…&topic=…  the product's sentences (the knowledge base), each with file and time
    GET /search?q=…&kind=sentence|case&product=…  the knowledge base, by meaning and wording (RAG retrieval)
    GET /assets?kind=replay&product=…  registered files (the new clip form's replay picker)
    GET /assets/{id}/media        the file itself, with Range support (the page seeks to a segment)
    GET /segments/{id}/frame      a frame ingestion tagged in a footage segment (HEVC footage may not
                                  play in every browser; the frame always shows)

Files are served only by their library id, never by a path from the request.
"""
import mimetypes
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from ..settings import ROOT
from .store import LibraryStore

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/quicktime", ".mov")


def _file(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def router(store: LibraryStore | None = None, catalog=None, knowledge=None) -> APIRouter:
    if store is None:
        from ..settings import Settings
        from . import library_schema

        store = LibraryStore.open(Settings.load().database_url, library_schema())
    if catalog is None:
        from ..workers.pilot import YamlCatalog

        catalog = YamlCatalog()
    r = APIRouter(tags=["library"])
    kb = {"kb": knowledge}

    def _kb():
        if kb["kb"] is None:
            from ..knowledge import E5Embedder, KnowledgeBase

            kb["kb"] = KnowledgeBase(store.pool, E5Embedder())
        return kb["kb"]

    @r.get("/products")
    def products():
        known = {p["product"]: p for p in store.products()}
        for name in catalog.ids():
            known.setdefault(name, {"product": name, "sell_blocks": 0, "shots": 0, "files": 0, "sentences": 0})
        return sorted(known.values(), key=lambda p: p["product"])

    @r.get("/segments")
    def segments(product: str = Query(min_length=1), kind: str | None = None, limit: int = Query(500, le=2000)):
        rows = store.segments(product, kind=kind, limit=limit)
        return [{"id": s["id"], "product": s["product"], "kind": s["kind"], "path": s["path"],
                 "start_ms": s["start_ms"], "end_ms": s["end_ms"], "shot_type": s["shot_type"], "color": s["color"],
                 "quality": s["quality"], "confidence": s["confidence"], "evidence": s["evidence"],
                 "text": s["text"][:300], "confirmed": s["confirmed"], "confirmed_by": s["confirmed_by"],
                 "task_id": s["task_id"], "media_url": f"/api/v1/library/assets/{s['asset_id']}/media",
                 "frame_url": f"/api/v1/library/segments/{s['id']}/frame" if s["frames"] else None}
                for s in rows]

    @r.get("/sentences")
    def sentences(product: str = Query(min_length=1), topic: str | None = None, complete: bool = False,
                  limit: int = Query(1000, le=5000)):
        """What the anchor said about the product, sentence by sentence (only sentences about it)."""
        return [{"id": x["id"], "segment_id": x["segment_id"], "path": x["path"], "start_ms": x["start_ms"],
                 "end_ms": x["end_ms"], "text": x["text"], "topic": x["topic"], "complete": x["complete"],
                 "confirmed": x["confirmed"], "has_words": x["has_words"], "picture": x["picture"],
                 "picture_note": x["picture_note"], "voice": x["voice"], "voice_issues": x["voice_issues"],
                 "picture_issues": x["picture_issues"], "usage": x["usage"], "speech_rate": x["speech_rate"],
                 "loudness_db": x["loudness_db"], "away_ms": x["away_ms"],
                 "media_url": f"/api/v1/library/assets/{x['asset_id']}/media"}
                for x in store.sentences(product, topic=topic, complete_only=complete, limit=limit)]

    @r.get("/search")
    def search(q: str = Query(min_length=1, max_length=500), kind: str = Query("sentence", pattern="^(sentence|case)$"),
               product: str | None = None, topic: str | None = None, category: str | None = None,
               hook_type: str | None = None, complete: bool = False, on_screen: bool = False,
               usage: str | None = Query(None, pattern="^(as_is|voice_only|skip)$"), include_unusable: bool = False,
               k: int = Query(10, ge=1, le=50)):
        """The knowledge base: sentences (or reference cases) closest to `q` in meaning or wording.
        Sentences judged unusable are left out unless `include_unusable`; `usage` picks as_is / voice_only."""
        hits = _kb().search(q, kind=kind, k=k, product=product, topic=topic, complete=complete, category=category,
                            hook_type=hook_type, on_screen=on_screen, usage=usage, include_unusable=include_unusable)
        out = []
        for h in hits:
            row = {key: (float(v) if key == "gmv" and v is not None else v) for key, v in h.row.items()
                   if key not in ("asset_id",)}
            if kind == "sentence":
                row["media_url"] = f"/api/v1/library/assets/{h.row['asset_id']}/media"
            out.append({**row, "score": round(h.score, 5),
                        "similarity": round(h.similarity, 4) if h.similarity is not None else None, "meaning_rank": h.meaning, "wording_rank": h.wording})
        return out

    @r.get("/assets")
    def assets(kind: str | None = Query(None, pattern="^(replay|footage)$"), product: str | None = None,
               limit: int = Query(200, le=1000)):
        """Registered files: the new clip form's replay picker (`kind=replay&product=…` puts the replays
        that talk about that product first)."""
        return [{"id": a["id"], "path": a["path"], "name": Path(a["path"]).name, "kind": a["kind"],
                 "duration_ms": a["duration_ms"], "status": a["status"], "product": a["product"],
                 "color": a["color"], "segments": a["segments"],
                 "processed_at": a["processed_at"].isoformat() if a["processed_at"] else None}
                for a in store.assets(kind, product, limit)]

    @r.get("/assets/{asset_id}/media")
    def media(asset_id: str):
        a = store.asset(asset_id)
        if a is None:
            raise HTTPException(404, f"no asset {asset_id}")
        path = _file(a["path"])
        if not path.is_file():
            raise HTTPException(410, f"asset {asset_id} is in the library but its file is gone: {a['path']}")
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    @r.get("/segments/{segment_id}/frame")
    def frame(segment_id: str):
        s = store.segment(segment_id)
        if s is None:
            raise HTTPException(404, f"no segment {segment_id}")
        frames = sorted(s["frames"], key=lambda f: f.get("product_visible") != "clear")
        for f in frames:
            path = _file(f.get("path", ""))
            if path.is_file():
                return FileResponse(path, media_type="image/jpeg")
        raise HTTPException(404, "no frame on disk for this segment")

    return r
