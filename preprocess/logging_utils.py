"""Logging, drop-reason tracking, and step timing."""
from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

LOGGER_NAME = "preprocess"


def setup_logging(logs_dir: Path, verbose: bool = True) -> logging.Logger:
    """Configure the file and console handlers."""
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    fh = logging.FileHandler(logs_dir / "pipeline.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    eh = logging.FileHandler(logs_dir / "errors.log", encoding="utf-8")
    eh.setLevel(logging.WARNING)
    eh.setFormatter(fmt)
    logger.addHandler(eh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO if verbose else logging.WARNING)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DropLogger:
    """Write dropped records to JSONL and count them by step and reason."""

    def __init__(self, path: Path, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        self._fh = open(self.path, mode, encoding="utf-8")
        self.counts: dict[tuple[str, str], int] = defaultdict(int)
        self.total_dropped = 0

    def log(self, *, record_id: Any, document_type: Any, subreddit: Any,
            window: Any, created_utc: Any, step: str, reason_code: str,
            message: str = "") -> None:
        obj = {
            "id": record_id,
            "document_type": document_type,
            "subreddit": subreddit,
            "window": window,
            "created_utc": created_utc,
            "step": step,
            "reason_code": reason_code,
            "message": message,
        }
        self._fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.counts[(step, reason_code)] += 1
        self.total_dropped += 1

    def log_many_from_frame(self, df, *, step: str, reason_code: str,
                            message: str = "") -> None:
        """Log a dropped DataFrame slice; absent metadata fields become null."""
        cols = {c: (df[c] if c in df.columns else None)
                for c in ["id", "document_type", "subreddit", "window", "created_utc"]}
        n = len(df)
        if n == 0:
            return
        ids = cols["id"].tolist() if cols["id"] is not None else [None] * n
        dts = cols["document_type"].tolist() if cols["document_type"] is not None else [None] * n
        subs = cols["subreddit"].tolist() if cols["subreddit"] is not None else [None] * n
        wins = cols["window"].tolist() if cols["window"] is not None else [None] * n
        cus = cols["created_utc"].tolist() if cols["created_utc"] is not None else [None] * n
        for i in range(n):
            obj = {
                "id": ids[i], "document_type": dts[i], "subreddit": subs[i],
                "window": wins[i], "created_utc": cus[i],
                "step": step, "reason_code": reason_code, "message": message,
            }
            self._fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.counts[(step, reason_code)] += n
        self.total_dropped += n

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass

    def counts_as_records(self) -> list[dict]:
        return [
            {"step": step, "reason_code": rc, "count": n}
            for (step, rc), n in sorted(self.counts.items())
        ]


class StepTimer:
    """Context manager recording timing and counts for a pipeline step."""

    def __init__(self, step_name: str, logger: Optional[logging.Logger] = None):
        self.step_name = step_name
        self.logger = logger or get_logger()
        self.start_iso = None
        self.end_iso = None
        self.t0 = None
        self.runtime_s = None
        self.input_count = 0
        self.output_count = 0
        self.dropped_count = 0
        self.drop_reasons: dict[str, int] = {}
        self.warnings: list[str] = []

    def __enter__(self) -> "StepTimer":
        self.start_iso = utcnow_iso()
        self.t0 = time.perf_counter()
        self.logger.info(f"[{self.step_name}] START")
        return self

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        self.logger.warning(f"[{self.step_name}] {msg}")

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.end_iso = utcnow_iso()
        self.runtime_s = round(time.perf_counter() - self.t0, 3)
        if exc_type is not None:
            self.logger.error(f"[{self.step_name}] FAILED after {self.runtime_s}s: {exc}")
            return False
        self.logger.info(
            f"[{self.step_name}] DONE in {self.runtime_s}s | "
            f"in={self.input_count} out={self.output_count} dropped={self.dropped_count}"
        )
        if self.drop_reasons:
            for rc, n in sorted(self.drop_reasons.items()):
                self.logger.info(f"[{self.step_name}]   drop {rc}: {n}")
        return False

    def as_dict(self) -> dict:
        return {
            "step": self.step_name,
            "start": self.start_iso,
            "end": self.end_iso,
            "runtime_s": self.runtime_s,
            "input_count": self.input_count,
            "output_count": self.output_count,
            "dropped_count": self.dropped_count,
            "drop_reasons": self.drop_reasons,
            "warnings": self.warnings,
        }
