"""Shared I/O, logging, and manifest utilities for analysis tasks."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve(path: str | os.PathLike, base: Path | None = None) -> Path:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (base or PROJECT_ROOT) / p


def load_config(path: str | os.PathLike) -> dict:
    with open(resolve(path), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def config_sha256(path: str | os.PathLike) -> str:
    with open(resolve(path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(resolve(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def gen_run_id() -> str:
    """Return a timestamped run identifier."""
    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


class JsonLogger:
    """Append-only structured JSON-line logger."""

    def __init__(self, log_path: str | os.PathLike, run_id: str, task: str,
                 echo: bool = True):
        self.path = resolve(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.task = task
        self.echo = echo

    def log(self, level: str, event: str, **fields: Any) -> None:
        rec = {
            "ts": utc_now_iso(),
            "run_id": self.run_id,
            "task": self.task,
            "level": level,
            "event": event,
            **fields,
        }
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if self.echo:
            print(f"[{level}] {event} " + " ".join(f"{k}={v}" for k, v in fields.items()),
                  file=sys.stderr)

    def info(self, event: str, **f: Any) -> None:
        self.log("INFO", event, **f)

    def warn(self, event: str, **f: Any) -> None:
        self.log("WARN", event, **f)

    def error(self, event: str, **f: Any) -> None:
        self.log("ERROR", event, **f)


def append_drop_reasons(records: Iterable[dict], run_id: str,
                        logs_dir: str | os.PathLike = "data/logs") -> int:
    """Append drop records to ``drop_reasons.jsonl`` with run metadata."""
    path = resolve(logs_dir) / "drop_reasons.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    ts = utc_now_iso()
    with open(path, "a", encoding="utf-8") as fh:
        for r in records:
            rec = dict(r)
            rec.setdefault("run_id", run_id)
            rec.setdefault("ts", ts)
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def _atomic_replace(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def write_parquet_atomic(table: pa.Table, path: str | os.PathLike,
                         compression: str = "snappy",
                         write_schema_sidecar: bool = True) -> Path:
    final = resolve(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(final.suffix + ".tmp")
    pq.write_table(table, tmp, compression=compression)
    _atomic_replace(tmp, final)
    if write_schema_sidecar:
        write_schema_json(table.schema, str(final) + ".schema.json")
    return final


def write_schema_json(schema: pa.Schema, path: str | os.PathLike) -> Path:
    final = resolve(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fields": [{"name": f.name, "type": str(f.type), "nullable": f.nullable}
                   for f in schema],
    }
    write_json_atomic(payload, final)
    return final


def write_json_atomic(obj: Any, path: str | os.PathLike, indent: int = 2) -> Path:
    final = resolve(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(final.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=indent, default=str)
    _atomic_replace(tmp, final)
    return final


def write_text_atomic(text: str, path: str | os.PathLike) -> Path:
    final = resolve(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(final.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    _atomic_replace(tmp, final)
    return final


def assert_schema(path: str | os.PathLike, expected: dict[str, str]) -> None:
    """Check required Arrow column names and types."""
    schema = pq.read_schema(resolve(path))
    actual = {f.name: str(f.type) for f in schema}
    for col, typ in expected.items():
        if col not in actual:
            raise ValueError(f"schema check failed: {path} missing column {col!r} "
                             f"(have {list(actual)})")
        if typ is not None and actual[col] != typ:
            raise ValueError(f"schema check failed: {path} col {col!r} is {actual[col]} "
                             f"expected {typ}")


def load_dataset(dir_path: str | os.PathLike, columns: list[str] | None = None):
    """Return a pyarrow Dataset (hive-partitioned) for a processed track."""
    return pads.dataset(resolve(dir_path), format="parquet", partitioning="hive")


def read_table(dir_path: str | os.PathLike, columns: list[str] | None = None) -> pa.Table:
    return load_dataset(dir_path).to_table(columns=columns)


def write_manifest(task_name: str, run_id: str, config_path: str | os.PathLike,
                   started_at: str, finished_at: str,
                   input_counts: dict, output_counts: dict,
                   parameter_dump: dict,
                   manifests_dir: str | os.PathLike = "data/manifests",
                   extra: dict | None = None) -> Path:
    started = _dt.datetime.fromisoformat(started_at)
    finished = _dt.datetime.fromisoformat(finished_at)
    manifest = {
        "run_id": run_id,
        "task": task_name,
        "config_path": str(resolve(config_path)),
        "config_sha256": config_sha256(config_path),
        "git_sha": git_sha(),
        "python_version": sys.version.split()[0],
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": (finished - started).total_seconds(),
        "input_counts": input_counts,
        "output_counts": output_counts,
        "parameter_dump": parameter_dump,
    }
    if extra:
        manifest.update(extra)
    path = resolve(manifests_dir) / f"{task_name}_{run_id}.json"
    write_json_atomic(manifest, path)
    return path


def write_halt(run_id: str, task: str, reason: str, detail: dict,
               logs_dir: str | os.PathLike = "data/logs",
               summary: str | None = None, gate_id: str | None = None,
               awaiting_human_ack: bool | None = None,
               traceback: str | None = None) -> Path:
    """Write a structured halt record."""
    payload = {"run_id": run_id, "task": task, "reason": reason,
               "ts": utc_now_iso()}
    if summary is not None:
        payload["summary"] = summary
    if gate_id is not None:
        payload["gate_id"] = gate_id
    if awaiting_human_ack is not None:
        payload["awaiting_human_ack"] = awaiting_human_ack
    payload["detail"] = detail
    if traceback is not None:
        payload["traceback"] = traceback
    path = resolve(logs_dir) / f"halt_{run_id}.json"
    write_json_atomic(payload, path)
    return path
