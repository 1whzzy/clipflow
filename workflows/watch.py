r"""Hands-off intake: keeps the library current as replays, footage and product sheets arrive.

    .\.venv\Scripts\python.exe -m workflows.watch                 # watch `material`, every 60 s
    .\.venv\Scripts\python.exe -m workflows.watch material D:\share\回放 --every 120
    .\.venv\Scripts\python.exe -m workflows.watch --once --dry-run   # what it would do now

`python -m foundation.dev` runs it as a supervised service (registry.SERVICES), like the workers.

Each pass:
1. Files settle first. A video is submitted once this watcher has seen it unchanged for `settle_s` (5 min)
   and ffprobe can read it: a replay still being copied in used to get a task per size change, each on half
   a file. (Its modification time alone can't tell: Explorer keeps the source's when copying.)
2. Replay or footage by length, not by folder name: 10 minutes or more is a replay. Short clips under
   `<款名>/[<颜色>/]` are that product's footage; footage whose 款名 has no product sheet yet is held and
   reported (it used to be filed as a "replay" and searched for every product).
3. Replays are filed without waiting for a person (unconfirmed; `--review` asks first). They are usable at
   once, and a person can still review a stretch later.
4. The catalog is followed: a new or edited product sheet re-files that product, and only that product, in
   every replay and its own footage (once per sheet version). The first pass only notes the sheets as
   they are, so starting the watcher doesn't re-file everything.
5. Filed files that disappeared are marked missing (clip runs skip them) and restored when they reappear.
6. A summary goes to `pilot/work/watch_state.json` for the 运行状态 page (clipflow/health.py).

Submitting is idempotent (the task key names the file's size and modification time, or the sheet
version), so a restart, two watchers, or the old `python -m workflows.ingest scan` never double-submit.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from workflows.ingest import VIDEO, IngestInput, IngestWorkflow, asset_path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "pilot" / "work" / "watch_state.json"
SETTLE_S = 300  # unchanged this long (and readable) before it is submitted
REPLAY_MIN_MS = 10 * 60 * 1000  # a replay is hours long; footage is phone clips of seconds to minutes
BROKEN_AFTER_S = 3600  # settled but still unreadable this long: reported as broken
DATE_LIKE = re.compile(r"^\d{1,4}([.\-_年月]\d{1,2})*")


@dataclass
class Watcher:
    folders: list[Path]
    repo: object  # foundation TaskRepository (submit)
    catalog: object  # ids(), get(name) (clipflow Catalog)
    library: object | None = None  # LibraryStore (filed_files, set_presence)
    probe: Callable[[str], int] | None = None  # file → duration in ms; raises when unreadable
    state_path: Path = STATE
    settle_s: float = SETTLE_S
    review_replays: bool = False
    now: Callable[[], float] = time.time
    state: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.state and self.state_path.exists():
            try:
                self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.state = {}
        self.state.setdefault("files", {})
        self.state.setdefault("sheets", None)

    # ---- one pass -------------------------------------------------------------------------------

    def tick(self, dry_run: bool = False) -> dict:
        now = self.now()
        sheets = self._sheets()
        changed = self._changed_sheets(sheets)
        filed = self._filed()
        submitted, waiting, held, broken, files = [], [], {}, [], {}
        for folder in self.folders:
            for f in sorted(folder.rglob("*")) if folder.is_dir() else []:
                if not f.is_file() or f.suffix.lower() not in VIDEO or f.name.startswith("."):
                    continue
                path = asset_path(str(f))
                st = f.stat()
                rec = self._observe(path, st, now)
                files[path] = rec
                if not rec["settled"]:
                    waiting.append(path)
                    continue
                if rec.get("duration_ms") is None:
                    rec["duration_ms"] = self._duration(path)
                if rec["duration_ms"] is None:  # unreadable: still copying, or broken
                    rec.setdefault("unreadable_since", now)
                    (broken if now - rec["unreadable_since"] > BROKEN_AFTER_S else waiting).append(path)
                    continue
                rec.pop("unreadable_since", None)
                kind, product, color = self._classify(f.relative_to(folder).parts, rec["duration_ms"], sheets)
                rec["kind"] = kind
                if kind == "held":
                    held.setdefault(product, []).append(path)
                    continue
                key = f"ingest:{path}:{st.st_size}:{int(st.st_mtime)}"
                if filed.get(path) == (st.st_size, int(st.st_mtime)):  # already in the library as it is now
                    inp = None
                elif kind == "replay":
                    inp = IngestInput(kind="replay", path=path, confirm=self.review_replays)
                else:
                    inp = IngestInput(kind="footage", path=path, products=[product], color=color, confirm=False)
                if inp:
                    submitted += self._submit(inp, key, kind, dry_run)
                # the catalog changed since this file was filed: those products again, once per sheet version
                redo = [n for n in changed if kind == "replay" or n == product]
                if redo:
                    tag = hashlib.sha1(json.dumps({n: sheets[n] for n in redo}, sort_keys=True).encode()
                                       ).hexdigest()[:10]
                    again = IngestInput(kind=kind, path=path, products=redo if kind == "replay" else [product],
                                        color=color if kind == "footage" else "", confirm=False)
                    submitted += self._submit(again, f"{key}:sheets:{tag}", kind, dry_run)
        missing, restored = self._presence(dry_run)
        self.state["files"] = files  # forget files that are gone from the folders
        if not dry_run:
            self.state["sheets"] = sheets
        summary = {"at": now, "submitted": submitted, "waiting_to_settle": waiting, "held_no_sheet": held,
                   "unreadable": broken, "sheets_changed": changed, "missing": missing, "restored": restored,
                   "files": len(files)}
        self.state["last"] = {k: (v if not isinstance(v, list) else v[:50]) for k, v in summary.items()}
        if not dry_run:
            self._save()
        return summary

    # ---- pieces ---------------------------------------------------------------------------------

    def _observe(self, path: str, st, now: float) -> dict:
        """Settled once this watcher has seen the same size and modification time for settle_s. The
        file's own modification time can't be trusted: Explorer keeps the source's when it copies, so a
        replay still being copied off the shared drive looks old while it grows."""
        old = self.state["files"].get(path)
        sig = [st.st_size, int(st.st_mtime)]
        rec = dict(old) if old and old.get("sig") == sig else {"sig": sig, "since": now}
        rec["settled"] = now - rec["since"] >= self.settle_s
        return rec

    def _duration(self, path: str) -> int | None:
        try:
            return int(self.probe(path)) if self.probe else None
        except Exception:  # noqa: BLE001  unreadable (incomplete moov, still copying …)
            return None

    def _classify(self, parts: tuple[str, ...], duration_ms: int, sheets: dict) -> tuple[str, str, str]:
        """('replay' | 'footage' | 'held', product, color)."""
        if duration_ms >= REPLAY_MIN_MS:
            return "replay", "", ""
        folder = parts[0] if len(parts) >= 2 else ""
        color = parts[1] if len(parts) >= 3 else ""
        if folder in sheets:
            return "footage", folder, color
        if folder and not DATE_LIKE.match(folder):
            return "held", folder, color  # a product's footage, but the product has no sheet yet
        return "held", "(未知款)", ""  # a short clip outside any product folder

    def _sheets(self) -> dict[str, str]:
        """{款名: hash of its sheet} for every product whose sheet loads."""
        out = {}
        for name in self.catalog.ids():
            try:
                sheet = self.catalog.get(name)
            except Exception:  # noqa: BLE001  an unfinished sheet: not a product yet
                continue
            dump = sheet.model_dump(mode="json") if hasattr(sheet, "model_dump") else sheet
            out[name] = hashlib.sha1(json.dumps(dump, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        return out

    def _changed_sheets(self, sheets: dict) -> list[str]:
        before = self.state.get("sheets")
        if before is None:  # first pass: note them as they are
            return []
        return sorted(n for n, h in sheets.items() if before.get(n) != h)

    def _submit(self, inp: IngestInput, key: str, kind: str, dry_run: bool) -> list[str]:
        if dry_run:
            return [f"{kind} {inp.path} {','.join(inp.products)}".strip()]
        row, new = self.repo.submit("ingest", IngestWorkflow.version, inp.model_dump(mode="json"),
                                    created_by="watcher", client_request_id=key,
                                    priority=10 if kind == "footage" else 0)
        return [row["id"]] if new else []

    def _filed(self) -> dict[str, tuple[int, int]]:
        """{path: (bytes, mtime)} of files the library holds (filed, waiting for review, or missing): such a
        file, unchanged, is not submitted again, whatever task filed it."""
        if self.library is None:
            return {}
        return {r["path"]: (int(r.get("bytes") or 0), int(float(r.get("mtime") or 0)))
                for r in self.library.filed_files()}

    def _presence(self, dry_run: bool) -> tuple[list[str], list[str]]:
        if self.library is None:
            return [], []
        rows = [r for r in self.library.filed_files() if r["status"] in ("processed", "missing")]
        gone = [r for r in rows if r["status"] == "processed" and not (ROOT / r["path"]).exists()
                and not Path(r["path"]).exists()]
        back = [r for r in rows if r["status"] == "missing"
                and ((ROOT / r["path"]).exists() or Path(r["path"]).exists())]
        if not dry_run:
            self.library.set_presence([r["id"] for r in gone], present=False)
            self.library.set_presence([r["id"] for r in back], present=True)
        return [r["path"] for r in gone], [r["path"] for r in back]

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(f".{os.getpid()}.part")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m workflows.watch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", default=["material"])
    ap.add_argument("--every", type=float, default=60, help="seconds between passes")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="say what would be submitted; change nothing")
    ap.add_argument("--settle", type=float, default=SETTLE_S, help="seconds a file must be unchanged")
    ap.add_argument("--review", action="store_true", help="replays wait for a person before filing")
    args = ap.parse_args(argv)

    from clipflow.ingest import probe_ms
    from clipflow.library import LibraryStore, library_schema
    from clipflow.settings import Settings
    from clipflow.workers.pilot import YamlCatalog
    from foundation import db
    from foundation.dispatch.postgres import PostgresDispatcher
    from foundation.settings import PlatformSettings
    from foundation.tasks import TaskRepository

    folders = [Path(f) if Path(f).is_absolute() else ROOT / f for f in args.folders]
    s = PlatformSettings.load()
    pool = db.open_pool(s.database_url, s.schema)
    db.check(pool)
    repo = TaskRepository(pool, PostgresDispatcher(s.database_url, s.schema))
    library = LibraryStore.open(Settings.load().database_url, library_schema())
    w = Watcher(folders, repo, YamlCatalog(), library, probe=lambda p: probe_ms(p), settle_s=args.settle,
                review_replays=args.review)
    while True:
        try:
            r = w.tick(dry_run=args.dry_run)
            line = (f"{time.strftime('%H:%M:%S')} {r['files']} files: {len(r['submitted'])} submitted, "
                    f"{len(r['waiting_to_settle'])} settling, {sum(map(len, r['held_no_sheet'].values()))} held "
                    f"(no sheet), {len(r['unreadable'])} unreadable, {len(r['missing'])} missing")
            print(line, flush=True)
            for item in r["submitted"] if args.dry_run else []:
                print("  ", item)
        except Exception as e:  # noqa: BLE001  e.g. the database restarting: try again next pass
            print(f"{time.strftime('%H:%M:%S')} pass failed: {type(e).__name__}: {e}", flush=True)
        if args.once:
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
