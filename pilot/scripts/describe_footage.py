"""Describe filed product clips part by part (agents/parts.py), for footage filed before ingestion did it (2026-12-04).
One vision call per four clips, from frames already on disk.

    python pilot/scripts/describe_footage.py 一帘竹吟 人间晚秋     # what would be described (dry run)
    python pilot/scripts/describe_footage.py --apply 一帘竹吟      # describe them
    python pilot/scripts/describe_footage.py --apply --all         # every product's undescribed clips
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from clipflow.ingest import CLIPS_PER_CALL, describe_shots
    from clipflow.run import Settings, real_context

    ap = argparse.ArgumentParser()
    ap.add_argument("products", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--again", action="store_true", help="also clips described before")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = real_context(Settings.load())  # kept: its pool closes with it
    store = ctx.library.store
    names = ctx.catalog.ids() if a.all else a.products
    if not names:
        ap.error("name products, or --all")
    for name in names:
        product = ctx.catalog.get(name)
        shots = [s for s in store.segments(name, kind="shot", limit=2000)
                 if a.again or not [p for p in (s["evidence"] or []) if isinstance(p, str)]]
        calls = -(-len(shots) // CLIPS_PER_CALL)
        if not a.apply:
            print(f"{name}: {len(shots)} clips to describe, about {calls} calls")
            continue
        got = describe_shots(ctx, product, shots)
        for n, (parts, note) in got.items():
            store.set_description(shots[n]["id"], parts, note)
        seen = Counter(p for parts, _ in got.values() for p in parts)
        print(f"{name}: described {len(got)} of {len(shots)}; parts: {dict(seen.most_common())}")


if __name__ == "__main__":
    main()
    import os

    sys.stdout.flush()
    os._exit(0)  # the context's background threads
