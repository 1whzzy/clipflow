"""Clipflow reads the library through the `AssetLibrary` interface (workers/base.py), so the graph
doesn't change. For a product the library knows nothing about yet, each question goes to the
fallback (the pilot's product sheets and shot tags), so jobs that worked before keep working.
"""
from dataclasses import dataclass

from ..contracts import AssetRange, Block, ProductBlocks, SourceVideo
from ..workers.pilot import _same_color
from .store import LibraryStore


def other_item(segment: dict) -> bool:
    """A selling stretch whose pictures mostly show another item (store.NOT_OTHER_ITEM), unless a person confirmed it."""
    return segment.get("kind") == "sell_block" and segment.get("quality") == "bad" and not segment.get("confirmed")


@dataclass
class PostgresLibrary:
    store: LibraryStore
    fallback: object | None = None  # another AssetLibrary

    def replays_for(self, product: str) -> list[SourceVideo]:
        """The product's replays, richest first: the most sentences about it that stand on their own
        with a usable picture (the knowledge base), then the rest, newest ingestion first."""
        seen: dict[str, None] = {p: None for p in self.store.richest_replays(product)}
        for s in self.store.segments(product, kind="sell_block"):  # newest ingestion first
            if not other_item(s):
                seen.setdefault(s["path"], None)
        if seen:
            return [SourceVideo(asset_id=p) for p in seen]
        return self.fallback.replays_for(product) if self.fallback else []

    def sentences(self, product: str, asset_id: str) -> list[dict]:
        """The knowledge base's sentences about `product` in this replay: {start_ms, end_ms, text}."""
        return self.store.sentences(product, asset_path=asset_id)

    def linked_blocks(self, product: str, asset_id: str) -> ProductBlocks | None:
        """The blocks a person confirmed; if none were, the ones ingestion filed on its own (found by the
        same 商品定位 Agent, high or medium confidence), so the run doesn't search the replay again."""
        rows = (self.store.segments(product, kind="sell_block", asset_path=asset_id, confirmed_only=True)
                or [r for r in self.store.segments(product, kind="sell_block", asset_path=asset_id) if not other_item(r)])
        if not rows:
            return None
        blocks = [Block(start_ms=r["start_ms"], end_ms=r["end_ms"], confidence=r["confidence"] or "high",
                        evidence=r["evidence"] or [r["text"][:30] or "（人工确认）"])
                  for r in sorted(rows, key=lambda r: r["start_ms"])]
        return ProductBlocks(asset_id=asset_id, product=product, blocks=blocks)

    def find(self, product: str, colors: list[str], shot_type: str | None, min_ms: int) -> list[tuple[str, AssetRange]]:
        shots = self.store.segments(product, kind="shot")
        if not shots:
            return self.fallback.find(product, colors, shot_type, min_ms) if self.fallback else []
        out = []
        # When none of the product's footage carries any of these colour names, the names disagree (the
        # tags came from a draft sheet, the sheet was corrected later): filtering by colour would only
        # hide all of its footage, as it did for 11 of 12 products on 2026-11-28.
        by_color = bool(colors) and any(s["color"] and _same_color(s["color"], c) for s in shots for c in colors)
        for s in shots:
            if shot_type and s["shot_type"] != shot_type:
                continue
            if by_color and not (s["color"] and any(_same_color(s["color"], c) for c in colors)):
                continue
            if s["end_ms"] - s["start_ms"] < min(min_ms, 2000):
                continue
            color = next((c for c in colors if s["color"] and _same_color(s["color"], c)), s["color"])
            out.append((s["path"], AssetRange(start_ms=s["start_ms"], end_ms=s["end_ms"], shot_type=s["shot_type"],
                                              color=color, quality=s["quality"], confirmed=s["confirmed"],
                                              parts=[p for p in (s["evidence"] or []) if isinstance(p, str)])))
        usable = [(p, r) for p, r in out if r.quality != "bad"]  # footage filed as bad only when nothing else is
        return usable or out

    def reference_images(self, product: str) -> list[str]:
        """Frames where ingestion saw this very product clearly."""
        refs = [f["path"] for s in self.store.segments(product, kind="shot") for f in s["frames"]
                if f.get("product_visible") == "clear" and f.get("same_item") == "yes" and f.get("path")]
        if refs:
            return refs[:2]
        return self.fallback.reference_images(product) if self.fallback else []
