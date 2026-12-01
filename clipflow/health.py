"""Clipflow's own health, shown on the workbench's 运行状态 page (foundation/registry.py CHECKS).

- model gateway: a one-token request, timed. The gateway timed out for an afternoon on 2026-11-26
  and every clip and intake task waited on it; this makes that visible before people wonder.
- GPU: is it there, how much memory is in use (transcription runs on it).

Each check returns {name, ok, message, ms}. A check never raises: a failure is a result.
"""
import subprocess
import time

SLOW_MS = 20_000  # an answer this slow makes 60-120 s agent calls likely to time out


def gateway() -> dict:
    import httpx

    from .settings import Settings

    s = Settings.load()
    if not s.llm_base_url or not s.llm_api_key:
        return {"name": "模型网关", "ok": False, "message": "没有配置（.env 里的 LLM_BASE_URL / LLM_API_KEY）"}
    t0 = time.monotonic()
    try:
        r = httpx.post(f"{s.llm_base_url}/v1/chat/completions", timeout=60,
                       headers={"Authorization": f"Bearer {s.llm_api_key}"},
                       json={"model": s.llm_model, "max_tokens": 1,
                             "messages": [{"role": "user", "content": "ping"}]})
        ms = round((time.monotonic() - t0) * 1000)
        if r.status_code != 200:
            from .llm.models import QUOTA_WORDS

            if any(w in r.text.lower() for w in QUOTA_WORDS):
                return {"name": "模型网关", "ok": False, "ms": ms,
                        "message": "账户额度不足：出片和入库会排队等待，充值后自动继续"}
            return {"name": "模型网关", "ok": False, "ms": ms,
                    "message": f"模型网关返回 {r.status_code}：出片和入库会失败"}
        if ms > SLOW_MS:
            return {"name": "模型网关", "ok": False, "ms": ms,
                    "message": f"模型网关很慢（{ms / 1000:.0f} 秒才回一个字）：出片和入库可能超时"}
        if _waiting_for_credit():  # a one-token ping still fits in a few fen; real calls don't (2026-11-28)
            return {"name": "模型网关", "ok": False, "ms": ms,
                    "message": "账户额度不足：小请求还能通过，正常的出片和入库被拒，任务在排队等充值"}
        return {"name": "模型网关", "ok": True, "ms": ms, "message": f"正常，{ms / 1000:.1f} 秒响应（{s.llm_model}）"}
    except httpx.HTTPError as e:
        ms = round((time.monotonic() - t0) * 1000)
        return {"name": "模型网关", "ok": False, "ms": ms,
                "message": f"模型网关没有响应（{type(e).__name__}）：出片和入库会失败"}


def gpu() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True)
        name, used, total, util = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
        memory = f"{int(used) / 1024:.1f}/{int(total) / 1024:.0f} GB"
        return {"name": "GPU", "ok": True, "message": f"{name}，显存 {memory}，使用率 {util}%"}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        return {"name": "GPU", "ok": False, "message": f"找不到 GPU（{type(e).__name__}）：语音转写会非常慢"}


def intake() -> dict:
    """Hands-off intake (workflows/watch.py): is the watcher running, and what is it waiting on?"""
    import json

    from .settings import ROOT

    name = "素材自动入库"
    from foundation.registry import SERVICES

    if "intake-watch" not in SERVICES:  # turned off on purpose (registry.SERVICES)
        return {"name": name, "ok": True, "message": "已暂停：新的回放和素材不会自动入库，需要时手动登记"}
    path = ROOT / "pilot" / "work" / "watch_state.json"
    try:
        last = json.loads(path.read_text(encoding="utf-8")).get("last") or {}
    except (OSError, json.JSONDecodeError):
        return {"name": name, "ok": False,
                "message": "没有在运行：新的回放和素材不会自动入库（python -m foundation.dev 会启动它）"}
    age = time.time() - float(last.get("at", 0))
    if age > 600:
        return {"name": name, "ok": False, "message": f"{age / 60:.0f} 分钟没有检查新文件：自动入库停了"}
    held = last.get("held_no_sheet") or {}
    problems = []
    if held:
        problems.append(f"{sum(map(len, held.values()))} 个实拍文件缺商品资料（{'、'.join(list(held)[:4])}）")
    if last.get("unreadable"):
        problems.append(f"{len(last['unreadable'])} 个文件打不开（可能已损坏）")
    if last.get("missing"):
        problems.append(f"{len(last['missing'])} 个已入库文件不见了")
    notes = [f"共 {last.get('files', 0)} 个文件"]
    if last.get("waiting_to_settle"):
        notes.append(f"{len(last['waiting_to_settle'])} 个正在复制或刚到，稳定后入库")
    notes += _queue_notes()
    if problems:
        return {"name": name, "ok": False, "message": "；".join(problems + notes)}
    return {"name": name, "ok": True, "message": "正常，" + "，".join(notes)}


def _queue_notes() -> list[str]:
    """Tasks waiting on the relay (deferred) and failed filings, from the platform's task table."""
    try:
        import psycopg

        from foundation.settings import PlatformSettings

        s = PlatformSettings.load()
        with psycopg.connect(s.database_url, connect_timeout=3) as conn:
            deferred = conn.execute(f"""SELECT count(*) FROM {s.schema}.tasks
                                        WHERE status = 'pending' AND current_step LIKE '等待：%%'""").fetchone()[0]
            # a failed filing counts until a later task for the same file is under way or done
            failed = conn.execute(
                f"""SELECT count(*) FROM {s.schema}.tasks f
                    WHERE f.workflow_type = 'ingest' AND f.status = 'failed'
                      AND NOT EXISTS (SELECT 1 FROM {s.schema}.tasks n
                                      WHERE n.workflow_type = 'ingest' AND n.created_at > f.created_at
                                        AND n.input->>'path' = f.input->>'path'
                                        AND n.status IN ('pending', 'running', 'waiting', 'succeeded'))"""
            ).fetchone()[0]
    except Exception:  # noqa: BLE001
        return []
    out = []
    if deferred:
        out.append(f"{deferred} 个任务在等模型网关恢复")
    if failed:
        out.append(f"{failed} 个入库任务失败，需要重试")
    return out


def _waiting_for_credit() -> bool:
    """Are tasks deferred because the relay account is out of credit (workflows raise Deferred)?"""
    try:
        import psycopg

        from foundation.settings import PlatformSettings

        st = PlatformSettings.load()
        with psycopg.connect(st.database_url, connect_timeout=3) as conn:
            return bool(conn.execute(f"""SELECT 1 FROM {st.schema}.tasks WHERE status = 'pending'
                                         AND current_step LIKE '等待：%%额度不足%%' LIMIT 1""").fetchone())
    except Exception:  # noqa: BLE001
        return False


def checks() -> list[dict]:
    return [gateway(), gpu(), intake()]
