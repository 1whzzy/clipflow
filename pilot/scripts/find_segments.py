"""Helpers for picking product segments out of a transcript.

The agent makes the editorial choice; this script does the mechanical parts.

  search    list transcript lines that mention the product (or any keyword), with context
  window    print the transcript between two times
  validate  check a segments.json for overlaps, bad times and missing roles, and print the total length

segments.json format:
{
  "source": "D:/footage/replay.mp4",
  "product": "示例裤A",
  "segments": [
    {"start": 4512.3, "end": 4519.8, "role": "opening", "hook": "痛点", "text": "...", "reason": "..."},
    {"start": 4602.0, "end": 4631.5, "role": "middle",  "hook": "",   "text": "...", "reason": "..."},
    {"start": 4710.2, "end": 4718.0, "role": "ending",  "hook": "",   "text": "...", "reason": "..."}
  ]
}
Segments are played in list order. Times are seconds in the source video.
"""
import argparse
import sys

import common

ROLES = {"opening", "middle", "ending"}


def cmd_search(args):
    data = common.load_json(args.transcript)
    rows = data["segments"]
    keywords = [k for k in args.keywords]
    hits = [i for i, r in enumerate(rows) if any(k in r["text"] for k in keywords)]
    if not hits:
        print("no matches; try shorter keywords, a nickname, or the color/material words")
        return
    shown = set()
    for i in hits:
        lo, hi = max(0, i - args.context), min(len(rows), i + args.context + 1)
        if i in shown:
            continue
        print("-" * 60)
        for j in range(lo, hi):
            shown.add(j)
            mark = ">>" if j in hits else "  "
            r = rows[j]
            print(f"{mark} [{common.fmt_ts(r['start'])}-{common.fmt_ts(r['end'])}] {r['text']}")
    first, last = rows[hits[0]]["start"], rows[hits[-1]]["end"]
    print("-" * 60)
    print(f"{len(hits)} matching lines, first at {common.fmt_ts(first)}, last at {common.fmt_ts(last)}")


def cmd_window(args):
    data = common.load_json(args.transcript)
    start, end = common.parse_ts(args.start), common.parse_ts(args.end)
    for r in data["segments"]:
        if r["end"] >= start and r["start"] <= end:
            print(f"[{common.fmt_ts(r['start'])}-{common.fmt_ts(r['end'])}] {r['text']}")


def cmd_validate(args):
    data = common.load_json(args.segments)
    segs = data.get("segments", [])
    problems = []
    if not segs:
        problems.append("no segments")
    for n, s in enumerate(segs, 1):
        if s.get("role") not in ROLES:
            problems.append(f"#{n}: role must be one of {sorted(ROLES)}")
        if not s["end"] > s["start"] >= 0:
            problems.append(f"#{n}: end must be after start")
    ordered = sorted(segs, key=lambda s: s["start"])
    for a, b in zip(ordered, ordered[1:]):
        if b["start"] < a["end"]:
            problems.append(f"overlap: {common.fmt_ts(a['start'])} and {common.fmt_ts(b['start'])}")
    roles = [s.get("role") for s in segs]
    if roles and roles[0] != "opening":
        problems.append("first segment should be the opening (hook)")
    total = sum(s["end"] - s["start"] for s in segs)
    for n, s in enumerate(segs, 1):
        print(f"{n}. {s.get('role', '?'):8} {common.fmt_ts(s['start'])} +{s['end'] - s['start']:5.1f}s  {s.get('hook', '')}")
    print(f"total length {total:.1f}s")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("OK")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("transcript")
    s.add_argument("keywords", nargs="+")
    s.add_argument("--context", type=int, default=3)
    s.set_defaults(func=cmd_search)
    w = sub.add_parser("window")
    w.add_argument("transcript")
    w.add_argument("start")
    w.add_argument("end")
    w.set_defaults(func=cmd_window)
    v = sub.add_parser("validate")
    v.add_argument("segments")
    v.set_defaults(func=cmd_validate)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
