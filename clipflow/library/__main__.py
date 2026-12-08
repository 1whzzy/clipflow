import sys
from collections import Counter

from foundation import db

from ..settings import Settings
from . import MIGRATIONS, LibraryStore, library_schema


def main(argv: list[str]) -> int:
    url, schema = Settings.load().database_url, library_schema()
    if not url:
        print("DATABASE_URL is not set (.env)")
        return 2
    if argv == ["migrate"]:
        version = db.migrate(url, schema, files=MIGRATIONS)
        print(f"schema {schema} is at version {version}")
        return 0
    if len(argv) == 2 and argv[0] == "find":
        store = LibraryStore.open(url, schema)
        rows = store.segments(argv[1])
        for r in rows:
            what = r["shot_type"] or "讲解"
            mark = "✓" if r["confirmed"] else " "
            print(f"{mark} {r['kind']:<10} {what:<12} {r['color'] or '':<6} {_t(r['start_ms'])}–{_t(r['end_ms'])}  "
                  f"{r['path']}")
        print(f"{len(rows)} segments for {argv[1]}")
        return 0
    if len(argv) == 2 and argv[0] == "sentences":
        rows = LibraryStore.open(url, schema).sentences(argv[1])
        for r in rows:
            mark = " " if r["complete"] else "…"
            pic = {"good": "画面好", "ok": "画面可", "bad": "仅声音", "unknown": "画面?"}[r["picture"]]
            print(f"{_t(r['start_ms'])}  {r['topic']:<5} {pic} {mark} {r['text']}")
        topics = Counter(r["topic"] for r in rows)
        print(f"{len(rows)} sentences for {argv[1]}: " + "，".join(f"{t} {n}" for t, n in topics.most_common()))
        return 0
    if argv == ["split"]:
        return split(LibraryStore.open(url, schema))
    if argv == ["stale"]:  # products whose sheet changed since their caches were prepared
        return stale(LibraryStore.open(url, schema))
    if argv and argv[0] == "prepare":  # after a sheet change: frame tags and screening again (model calls)
        return prepare(LibraryStore.open(url, schema), argv[1:])
    if argv == ["assess"]:  # judge voice and picture of filed sentences separately (library/assess.py)
        return assess_all(LibraryStore.open(url, schema))
    if argv and argv[0] == "screen":  # compliance-screen filed sentences (clipflow/screening.py)
        return screen_all(LibraryStore.open(url, schema), argv[1:])
    print("usage: python -m clipflow.library migrate | find <款名> | sentences <款名> | split | assess | screen [款名…] | stale | prepare [款名…]")
    return 2


# Frame tags, compliance screening and agent answers are cached by their whole question, product sheet
# included. Editing a sheet (2026-11-28: colours and selling points corrected) silently invalidated all
# of them, and the next clip of each product paid for it (~80 s re-tagging frames). `prepare` redoes it
# ahead of time; `stale` says which products need it.

def _sheet_hash(product) -> str:
    from ..storage.artifacts import content_hash

    return content_hash(product.model_dump(mode="json"))


def stale(store: LibraryStore) -> int:
    from ..run import real_context
    from ..settings import Settings

    ctx = real_context(Settings.load())
    names = sorted(p["product"] for p in store.products() if p["sentences"] or p["shots"])
    out = []
    for name in names:
        try:
            sheet = ctx.catalog.get(name)
        except KeyError:
            continue
        done = ctx.store.get_cached(f"prepared-{name}")
        if not done or done.get("sheet") != _sheet_hash(sheet):
            out.append(name)
    print(("needs prepare: " + " ".join(out)) if out else "all prepared for their current sheets")
    return 1 if out else 0


def prepare(store: LibraryStore, products: list[str]) -> int:
    """Tag the frames of each product's filed selling stretches the way a clip run asks (per stretch,
    `frames_per_call` a call) and screen its sentences, for the current sheet. Cached: only what changed
    is asked again. Uses the model relay."""
    import time

    from ..agents import AgentFailed, VisionAgent
    from ..agents.vision import VisionInput
    from ..contracts import TimeRange
    from ..run import real_context
    from ..screening import screen
    from ..settings import Settings

    ctx = real_context(Settings.load())
    names = products or sorted(p["product"] for p in store.products() if p["sentences"])
    failed = 0
    for name in names:
        t = time.time()
        sheet = ctx.catalog.get(name)
        refs = ctx.library.reference_images(name)
        inputs = []
        for rep in ctx.library.replays_for(name)[:2]:  # the replays a clip run would use first
            blocks = ctx.library.linked_blocks(name, rep.asset_id)
            for b in blocks.blocks if blocks else []:
                frames = ctx.frames.sample(rep.asset_id, [TimeRange(start_ms=b.start_ms, end_ms=b.end_ms)],
                                           ctx.limits.frame_every_ms)
                step = ctx.limits.frames_per_call
                inputs += [VisionInput(product=sheet.name, category=sheet.category, colors=sheet.colors,
                                       frames=frames[i:i + step], reference_paths=refs)
                           for i in range(0, len(frames), step)]
        bad = sum(isinstance(r, AgentFailed) for r in VisionAgent().run_many(inputs, ctx.models, ctx.store, 4))
        texts = [r["text"] for r in store.sentences(name)]
        screened = screen(ctx.models, ctx.store, sheet, texts, concurrency=3)
        if not bad and len(screened) == len(set(texts)):
            ctx.store.put_cached(f"prepared-{name}", {"sheet": _sheet_hash(sheet), "at": time.time()})
        else:
            failed += 1
        print(f"{name}: {len(inputs)} frame batches ({bad} failed), {len(screened)}/{len(set(texts))} sentences "
              f"screened, {time.time() - t:.0f}s", flush=True)
    return 1 if failed else 0


def assess_all(store: LibraryStore) -> int:
    """Assess every sentence not yet assessed with the current rules. Local only (no model calls):
    the editing rules, the audio level, OpenCV. Safe to stop and run again: it picks up where it was."""
    import time
    from collections import Counter

    from ..ingest import assess_sentences
    from ..run import real_context
    from ..settings import Settings
    from .assess import ASSESSED

    todo = store.unassessed(ASSESSED)
    print(f"{len(todo)} sentences to assess", flush=True)
    ctx = real_context(Settings.load())
    by_file: dict[str, list[dict]] = {}
    for r in todo:
        by_file.setdefault(r["path"], []).append(r)
    counts, t0, done = Counter(), time.time(), 0
    for path, rows in by_file.items():
        judged = assess_sentences(ctx, path, [dict(r) for r in rows])
        for r, a in zip(rows, judged, strict=True):
            store.set_assessment(r["id"], a)
            counts[(a["voice"], a["usage"])] += 1
        done += len(rows)
        print(f"  {done}/{len(todo)} ({time.time() - t0:.0f}s) {path}", flush=True)
    for (voice, usage), n in sorted(counts.items()):
        print(f"voice {voice:<7} usage {usage:<10} {n}")
    return 0


def screen_all(store: LibraryStore, products: list[str]) -> int:
    """Screen every filed sentence not screened yet (cached: running it again only does what's new)."""
    from ..run import real_context
    from ..screening import risky, screen
    from ..settings import Settings

    ctx = real_context(Settings.load())
    names = products or sorted({p["product"] for p in store.products() if p["sentences"]})
    for name in names:
        texts = [r["text"] for r in store.sentences(name)]
        verdicts = screen(ctx.models, ctx.store, ctx.catalog.get(name), texts)
        flagged = [t for t in texts if risky(verdicts.get(t, []))]
        print(f"{name}: {len(verdicts)}/{len(texts)} screened, {len(flagged)} would be sent back"
              + (f", e.g. 「{flagged[0][:30]}」" if flagged else ""), flush=True)
    return 0


def split(store: LibraryStore) -> int:
    """Split every selling stretch filed before sentences existed (migration 003), file by file. Uses
    the model gateway and, for stretches without word timestamps yet, the GPU."""
    from ..ingest import selling_sentences
    from ..run import real_context
    from . import SentenceRow

    ctx = real_context(Settings.load())
    todo = store.unsplit_blocks()
    by_file: dict[str, list[dict]] = {}
    for b in todo:
        by_file.setdefault(b["path"], []).append(b)
    print(f"{len(todo)} stretches in {len(by_file)} files to split")
    for path, blocks in by_file.items():
        segs = [{"kind": "sell_block", "product": b["product"], "start_ms": b["start_ms"], "end_ms": b["end_ms"],
                 "id": b["id"]} for b in blocks]
        try:
            done = selling_sentences(ctx, path, segs, step=lambda name: print(f"  {name}", flush=True))
        except Exception as e:  # one file's failure doesn't stop the rest; run again to retry it
            print(f"  {path}: failed: {e}")
            continue
        for seg in done:
            store.set_sentences(seg["id"], [SentenceRow(**x) for x in seg["sentences"]], seg["skipped"], "split")
            if seg.get("quality") == "bad":  # its pictures mostly show another item (ingest.shows_other_item)
                store.set_quality(seg["id"], "bad")
        kept, skipped = sum(len(x["sentences"]) for x in done), sum(x["skipped"] for x in done)
        print(f"{path}: kept {kept} sentences, skipped {skipped}")
    return 0


def _t(ms: int) -> str:
    s = ms // 1000
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
