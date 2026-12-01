r"""Make many videos with one command, for testing (2026-12-01).

    .\.venv\Scripts\python.exe -m workflows.batch                     # one video of every product that has footage
    .\.venv\Scripts\python.exe -m workflows.batch --each 3            # three different ones of each
    .\.venv\Scripts\python.exe -m workflows.batch 人间晚秋 温润素言      # only these products

The platform must be running (python -m foundation.dev): this puts the jobs in its queue, where the clip
worker makes several at once. The plan is not stopped at for a person (`confirm_plan` off). Every finished
video waits in the workbench for its review as always; nothing is approved here. As they finish they are also copied to
renders/批量_<day>_<time>/, those that miss the quality bar to 未达标/ below it, with the reasons in 结果.txt.
Stopping this command doesn't stop the jobs.
"""
import argparse
import shutil
import sys
import time
import uuid
from pathlib import Path

from foundation.artifacts import LocalStorage
from foundation.db import check, open_pool
from foundation.dispatch.postgres import PostgresDispatcher
from foundation.settings import ROOT, PlatformSettings
from foundation.tasks import TaskRepository

from .clip import ClipInput, ClipWorkflow

ENDED = ("waiting", "failed", "succeeded", "cancelled")


def products_with_footage() -> list[str]:
    from clipflow.run import library_for
    from clipflow.settings import Settings
    from clipflow.workers.pilot import YamlCatalog

    library = library_for(Settings.load())
    return [p for p in YamlCatalog().ids() if library.replays_for(p)]


def job(product: str) -> dict:
    """A clip job: no stop at the plan, and unlike the product's earlier videos."""
    return ClipInput.model_validate({"mode": "slice", "product_id": product,
                                     "options": {"confirm_plan": False, "different": True}}).model_dump(mode="json")


def order(products: list[str], each: int) -> list[str]:
    """Every product once before any comes again: by then its first video's lines are known."""
    return [p for _ in range(each) for p in products]


def submit(repo: TaskRepository, products: list[str], each: int, by: str) -> dict[str, str]:
    """{task id: product}."""
    return {repo.submit(ClipWorkflow.type, ClipWorkflow.version, job(p), created_by=by,
                        client_request_id=f"batch-{uuid.uuid4().hex}")[0]["id"]: p for p in order(products, each)}


def state_of(repo: TaskRepository, task_id: str) -> dict:
    """{status, problems, video: its place in the platform's storage or None, seconds, same: share of reused lines}."""
    with repo.pool.connection() as conn:
        t = conn.execute("SELECT status, error, extract(epoch FROM updated_at - started_at) AS s "
                         "FROM tasks WHERE id = %s", (task_id,)).fetchone()
        w = conn.execute("SELECT id, key, payload FROM waitpoints WHERE task_id = %s AND status = 'open'",
                         (task_id,)).fetchone()
        a = conn.execute("SELECT location FROM artifacts WHERE task_id = %s AND kind IN ('preview_video', 'video') "
                         "ORDER BY created_at DESC LIMIT 1", (task_id,)).fetchone()
    flags = (w["payload"].get("flags") or []) if w else []
    same = next((f.partition(":")[2] for f in flags if f.startswith("same_as_earlier")), "")
    problems = list((w["payload"].get("must_fix") or []) if w else [])
    if w and w["key"] != "review_video":
        problems.append("等人处理：" + w["key"])
    if t["status"] == "failed":
        problems.append((t["error"] or "").strip().splitlines()[0][:200] if t["error"] else "失败")
    return {"status": t["status"], "problems": problems, "video": a["location"] if a else None,
            "seconds": float(t["s"] or 0), "same": same}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("products", nargs="*", help="款名 (default: every product with a replay)")
    p.add_argument("--each", type=int, default=1, help="videos per product, all different (default 1)")
    p.add_argument("--by", default="批量测试")
    args = p.parse_args(argv)
    s = PlatformSettings.load()
    pool = open_pool(s.database_url, s.schema, max_size=2)
    check(pool)
    repo, storage = TaskRepository(pool, PostgresDispatcher(s.database_url, s.schema)), LocalStorage(s.files_dir)
    products = args.products or products_with_footage()
    folder = ROOT / "renders" / time.strftime("批量_%m%d_%H%M")
    folder.mkdir(parents=True, exist_ok=True)
    todo = submit(repo, products, max(1, args.each), args.by)
    print(f"{len(todo)} 条已排队：{'、'.join(products)}" + (f"，每款 {args.each} 条" if args.each > 1 else "")
          + f"\n成片会放到 {folder}\n", flush=True)
    t0, count, lines, good = time.time(), dict.fromkeys(products, 0), [], 0
    while todo:
        time.sleep(3)
        for task_id in list(todo):
            st = state_of(repo, task_id)
            if st["status"] not in ENDED:
                continue
            product = todo.pop(task_id)
            count[product] += 1
            name = f"{product}_{count[product]}"
            ok = st["status"] in ("waiting", "succeeded") and not st["problems"] and st["video"]
            good += bool(ok)
            if st["video"]:
                target = folder if ok else folder / "未达标"
                target.mkdir(exist_ok=True)
                shutil.copy(storage.path(st["video"]), target / f"{name}{Path(st['video']).suffix}")
            line = f"{'✓ 达标' if ok else '✗ 未达标'}  {name}  {st['seconds']:.0f} 秒" + (
                "  " + "；".join(st["problems"]) if st["problems"] else "") + (
                f"  （{st['same']} 的话和这款之前的视频相同：可用的素材快用完了）" if st["same"] else "")
            lines.append(line)
            print(f"[{(time.time() - t0) / 60:4.1f} 分]  {line}", flush=True)
            (folder / "结果.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    minutes = (time.time() - t0) / 60
    end = f"\n{good}/{len(lines)} 条达标，共 {minutes:.1f} 分钟，平均每条 {minutes * 60 / max(1, len(lines)):.0f} 秒"
    print(end, flush=True)
    (folder / "结果.txt").write_text("\n".join(lines) + "\n" + end, encoding="utf-8")
    pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
