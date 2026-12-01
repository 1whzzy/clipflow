import argparse
import sys
import time

from ..settings import ROOT, Settings
from . import open_knowledge
from .cases import load_all


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m clipflow.knowledge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("import", help="(re)import the reference libraries from the project folder")
    sub.add_parser("index", help="embed every sentence and case without a vector")
    sub.add_parser("stats")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--cases", action="store_true", help="search the reference libraries instead of sentences")
    s.add_argument("--product")
    s.add_argument("--topic")
    s.add_argument("--category")
    s.add_argument("--complete", action="store_true")
    s.add_argument("--on-screen", action="store_true", help="only sentences whose picture can be shown")
    s.add_argument("--usage", choices=["as_is", "voice_only", "skip"], help="only sentences with this use")
    s.add_argument("--all", action="store_true", help="also sentences judged unusable")
    s.add_argument("-k", type=int, default=10)
    args = ap.parse_args(argv)

    settings = Settings.load()
    if not settings.database_url:
        print("DATABASE_URL is not set (.env)")
        return 2
    kb = open_knowledge(settings)
    if args.cmd == "import":
        rows = load_all(ROOT)
        print(kb.import_cases(rows))
        print("now run: python -m clipflow.knowledge index")
    elif args.cmd == "index":
        t = time.time()
        print(kb.index(), f"{time.time() - t:.0f}s")
    elif args.cmd == "stats":
        with kb.pool.connection() as conn:
            for table in ("sentences", "cases"):
                r = conn.execute(f"SELECT count(*) AS n, count(embedding) AS v FROM {table}").fetchone()
                print(f"{table}: {r['n']} rows, {r['v']} with a vector")
            for r in conn.execute("SELECT category, count(*) AS n FROM cases GROUP BY 1 ORDER BY 2 DESC LIMIT 12"):
                print(f"  {r['category'] or '(none)'}: {r['n']}")
    else:
        hits = kb.search(args.query, kind="case" if args.cases else "sentence", k=args.k, product=args.product,
                         topic=args.topic, category=args.category, complete=args.complete,
                         on_screen=args.on_screen, usage=args.usage, include_unusable=args.all)
        for h in hits:
            pic = {"as_is": "原样用", "voice_only": "仅声音", "skip": "不用"}.get(h.row.get("usage")) or                 {"good": "画面好", "ok": "画面可", "bad": "仅声音", "unknown": "画面?"}.get(h.row.get("picture"), "")
            if h.row.get("voice") in ("usable", "poor"):
                from ..library.assess import label

                pic += "·" + label(h.row.get("voice_issues") or [])[:16]
            where = f"{h.row.get('product', '')} {h.row.get('topic') or h.row.get('hook_type') or ''} {pic}"
            sim = f"{h.similarity:.3f}" if h.similarity is not None else "  -  "
            ranks = f"{sim} 义{h.meaning or '-'}/字{h.wording or '-'}"
            print(f"{h.score:.4f} {ranks:<15} {where:<16} {h.text[:90].replace(chr(10), ' / ')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
