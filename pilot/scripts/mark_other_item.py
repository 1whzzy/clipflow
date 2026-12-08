"""Mark filed selling stretches whose pictures mostly show another item (ingest.shows_other_item), for replays filed
before ingestion checked that (2026-12-04). No model call: the evidence is the frame tags already on hand, those stored
with the stretch at filing and those clip runs saved (pilot/work/artifacts/frame_tags, the same 画面理解 answers).

    python pilot/scripts/mark_other_item.py            # dry run: what would be marked
    python pilot/scripts/mark_other_item.py --apply    # mark them; the undo list goes to pilot/work/other_item_marks.json
    python pilot/scripts/mark_other_item.py --undo     # put back what the last --apply changed

A marked stretch stays in the library (quality 'bad' on a sell_block); its sentences are left out of the product's
knowledge (store.NOT_OTHER_ITEM) until a person confirms the stretch.
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
UNDO = ROOT / "pilot" / "work" / "other_item_marks.json"


def run_tags() -> dict:
    """{(product, asset): {at_ms: same_item}} from the frame tags clip runs saved."""
    out: dict = defaultdict(dict)
    for f in glob.glob(str(ROOT / "pilot" / "work" / "artifacts" / "frame_tags" / "*.json")):
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        d = d.get("data", d)
        for t in d.get("tags", []):
            if t.get("same_item"):
                out[(d.get("product"), t["asset_id"])][t["at_ms"]] = t["same_item"]
    return out


def main() -> None:
    from clipflow.ingest import shows_other_item
    from clipflow.run import Settings, real_context

    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--undo", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = real_context(Settings.load())  # kept: its pool closes with it
    store = ctx.library.store
    if a.undo:
        for m in json.loads(UNDO.read_text(encoding="utf-8")):
            store.set_quality(m["id"], m["was"])
        print(f"put back {len(json.loads(UNDO.read_text(encoding='utf-8')))} stretches")
        return
    tags = run_tags()
    with store.pool.connection() as conn:
        segs = conn.execute(
            """SELECT s.id, s.product, s.start_ms, s.end_ms, s.frames, s.quality, s.confirmed, a.path,
                      (SELECT count(*) FROM sentences x WHERE x.segment_id = s.id) AS n
               FROM segments s JOIN assets a ON a.id = s.asset_id
               WHERE s.kind = 'sell_block' AND a.status = 'processed' ORDER BY s.product, a.path, s.start_ms""").fetchall()
    marks, by_product = [], defaultdict(lambda: [0, 0, 0, 0])
    for s in segs:
        seen = {f["at_ms"]: f.get("same_item") for f in (s["frames"] or []) if f.get("same_item")}
        seen |= {t: v for t, v in tags.get((s["product"], s["path"]), {}).items() if s["start_ms"] <= t <= s["end_ms"]}
        frames = [{"same_item": v} for v in seen.values()]
        p = by_product[s["product"]]
        p[0] += 1
        p[2] += s["n"]
        if s["confirmed"] or s["quality"] == "bad" or not shows_other_item(frames):
            continue
        p[1] += 1
        p[3] += s["n"]
        no = sum(f["same_item"] == "no" for f in frames)
        marks.append({"id": str(s["id"]), "was": s["quality"], "product": s["product"], "path": s["path"],
                      "start_ms": s["start_ms"], "end_ms": s["end_ms"], "frames": f"{no}/{len(frames)} another item"})
    for prod, (n, m, sent, gone) in sorted(by_product.items(), key=lambda x: -x[1][3] / max(1, x[1][2])):
        print(f"{prod}: {m} of {n} stretches show another item; {gone} of {sent} sentences left out")
    if not a.apply:
        print(f"dry run: {len(marks)} stretches would be marked (--apply to mark them)")
        return
    UNDO.parent.mkdir(parents=True, exist_ok=True)
    UNDO.write_text(json.dumps(marks, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in marks:
        store.set_quality(m["id"], "bad")
    print(f"marked {len(marks)} stretches; undo list: {UNDO}")


if __name__ == "__main__":
    main()
    import os

    sys.stdout.flush()
    os._exit(0)  # the context's background threads
