"""I/O, configuration, and run-manifest helpers."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def config_hash(path: Path) -> str:
    """SHA-256 of the raw config file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def deep_get(cfg: dict, dotted: str, default=None):
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def write_interim(df: pd.DataFrame, interim_dir: Path, step_dir: str,
                  filename: str = "records.parquet") -> Path:
    out = Path(interim_dir) / step_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def read_interim(interim_dir: Path, step_dir: str,
                 filename: str = "records.parquet") -> pd.DataFrame:
    path = Path(interim_dir) / step_dir / filename
    return pd.read_parquet(path, engine="pyarrow")


def interim_exists(interim_dir: Path, step_dir: str,
                   filename: str = "records.parquet") -> bool:
    return (Path(interim_dir) / step_dir / filename).exists()


def _sanitize(value: Any) -> str:
    s = "null" if value is None else str(value)
    return s.replace("/", "_").replace(" ", "_")


def write_partitioned(df: pd.DataFrame, base_dir: Path, columns: list[str],
                      partition_by: list[str], filename: str = "part-000.parquet",
                      force: bool = True) -> int:
    """Write ``df[columns]`` to Hive-style partitions and return file count."""
    base_dir = Path(base_dir)
    n_files = 0
    keep = [c for c in columns if c in df.columns]
    for key, group in df.groupby(partition_by, dropna=False, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        parts = [f"{col}={_sanitize(val)}" for col, val in zip(partition_by, key)]
        out_dir = base_dir.joinpath(*parts)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / filename
        if path.exists() and not force:
            continue
        group[keep].to_parquet(path, index=False, engine="pyarrow")
        n_files += 1
    return n_files


def read_partitioned(base_dir: Path) -> pd.DataFrame:
    """Read all parquet parts under a partitioned base dir into one frame."""
    base_dir = Path(base_dir)
    files = sorted(base_dir.rglob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(f, engine="pyarrow") for f in files),
                     ignore_index=True)


def load_step_module(step_file: Path) -> types.ModuleType:
    """Load a numerically prefixed step file as a Python module."""
    step_file = Path(step_file)
    mod_name = "preprocess_step_" + step_file.stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(mod_name, step_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load step module: {step_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def git_commit_hash(repo_dir: Path) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_dir),
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def package_versions(packages: list[str]) -> dict[str, Optional[str]]:
    versions: dict[str, Optional[str]] = {}
    import importlib
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = getattr(mod, "__version__", None)
        except Exception:
            versions[pkg] = None
    return versions


def write_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)


def build_manifest(*, run_id: str, timestamp: str, config_path: Path,
                   cfg_hash: str, input_dir: Path, output_dir: Path,
                   repo_dir: Path, n_files_discovered: int,
                   n_records_processed: int, random_seed: int,
                   status: str, extra: Optional[dict] = None) -> dict:
    manifest = {
        "run_id": run_id,
        "timestamp": timestamp,
        "git_commit": git_commit_hash(repo_dir),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions(
            ["pandas", "pyarrow", "numpy", "spacy", "langdetect", "yaml",
             "bs4", "datasketch", "nltk"]
        ),
        "config_path": str(config_path),
        "config_hash": cfg_hash,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "n_files_discovered": n_files_discovered,
        "n_records_processed": n_records_processed,
        "random_seed": random_seed,
        "status": status,
    }
    if extra:
        manifest.update(extra)
    return manifest
