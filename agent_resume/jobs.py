"""Background job runner for long operations (ingest).

Ingest over a few hundred PDFs takes minutes. Running it inline blocks an MCP
stdio loop long enough for hosts to time out and kill the connection, so it runs
as a detached subprocess and callers poll for status instead.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from resume_rag import config

_procs: dict[str, subprocess.Popen] = {}
_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _job_path(job_id: str) -> Path:
    return config.JOBS_DIR / f"{job_id}.json"


def _write(job: dict) -> dict:
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    _job_path(job["job_id"]).write_text(
        json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return job


def _read(job_id: str) -> dict | None:
    p = _job_path(job_id)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def start_ingest(*, reset: bool = False, folder: str | None = None) -> dict[str, Any]:
    """Launch ingest detached. Returns immediately with a job_id."""
    job_id = f"ingest_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    config.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.JOBS_DIR / f"{job_id}.log"

    corpus_root = config.require_corpus_root()
    cmd = [sys.executable, "-m", "resume_rag.ingest", "--corpus", str(corpus_root)]
    if reset:
        cmd.append("--reset")
    if folder:
        cmd.extend(["--folder", folder])

    import os

    env = dict(os.environ)
    env["RESUME_CORPUS"] = str(corpus_root)
    env_path = str(config.AI_ROOT)
    existing = env.get("PYTHONPATH") or ""
    if env_path not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (env_path + os.pathsep + existing) if existing else env_path

    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        cwd=str(corpus_root),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    with _lock:
        _procs[job_id] = proc

    return _write(
        {
            "job_id": job_id,
            "kind": "ingest",
            "state": "running",
            "reset": reset,
            "folder": folder,
            "pid": proc.pid,
            "started_at": _now(),
            "finished_at": None,
            "exit_code": None,
            "log": str(log_path),
        }
    )


def status(job_id: str, log_tail_lines: int = 25) -> dict[str, Any]:
    job = _read(job_id)
    if not job:
        return {"ok": False, "error": "unknown_job", "job_id": job_id}

    if job.get("state") == "running":
        proc = _procs.get(job_id)
        rc = proc.poll() if proc is not None else None
        if rc is None and proc is None:
            # Another process owns it (e.g. MCP restarted); fall back to liveness check.
            rc = _probe_exit(job.get("pid"))
        if rc is not None:
            job["state"] = "done" if rc == 0 else "failed"
            job["exit_code"] = rc
            job["finished_at"] = _now()
            _write(job)

    log_path = Path(job.get("log") or "")
    tail = ""
    if log_path.is_file():
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-log_tail_lines:])
        except Exception:
            tail = ""
    job = dict(job)
    job["ok"] = True
    job["log_tail"] = tail
    return job


def _probe_exit(pid: int | None) -> int | None:
    """Best-effort: if the pid is gone, treat the job as finished."""
    if not pid:
        return None
    try:
        import psutil  # type: ignore

        return None if psutil.pid_exists(int(pid)) else 0
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {int(pid)}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return None if str(pid) in (out.stdout or "") else 0
    except Exception:
        return None


def list_jobs(limit: int = 20) -> list[dict]:
    if not config.JOBS_DIR.is_dir():
        return []
    files = sorted(
        config.JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return [j for j in (_read(p.stem) for p in files[:limit]) if j]
