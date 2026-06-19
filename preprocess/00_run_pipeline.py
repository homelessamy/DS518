#!/usr/bin/env python3
"""Run the preprocessing steps and manage their intermediate outputs."""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import DS518.preprocess.io_utils as io_utils  # noqa: E402
import DS518.preprocess.logging_utils as logging_utils  # noqa: E402

PROJECT_ROOT = _HERE.parents[1]

# Each module exposes run(df, ctx); steps 01-10 also define INTERIM_DIR.
STEP_FILES = [
    "01_load_jsonl.py",
    "02_validate_schema.py",
    "03_normalize_metadata.py",
    "04_filter_bots_spam.py",
    "05_construct_text.py",
    "06_clean_text.py",
    "07_deduplicate.py",
    "08_detect_language.py",
    "09_quality_filter.py",
    "10_normalize_tracks.py",
    "11_write_outputs.py",
    "12_generate_report.py",
]


class Context:
    """Mutable run state shared across steps."""

    def __init__(self):
        self.cfg = {}
        self.paths = {}
        self.logger = None
        self.drop_logger = None
        self.report_data = {}
        self.step_stats = []
        self.run_id = None
        self.run_timestamp = None
        self.config_path = None
        self.config_hash = None
        self.dry_run = False
        self.sample_per_file = None
        self.n_files_discovered = 0


def _resolve(path_str: str, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (root / p)


def build_paths(cfg: dict, args) -> dict:
    p = cfg.get("paths", {})
    root = PROJECT_ROOT
    input_dir = _resolve(args.input_dir or p.get("input_dir", "data/raw"), root)
    output_dir = _resolve(args.output_dir or p.get("output_dir", "data"), root)
    paths = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "interim_dir": output_dir / "interim",
        "processed_dir": output_dir / "processed",
        "logs_dir": output_dir / "logs",
        "reports_dir": output_dir / "reports",
        "bot_blocklist": _resolve(p.get("bot_blocklist", "config/bot_blocklist.yaml"), root),
        "reddit_stopwords": _resolve(p.get("reddit_stopwords", "config/reddit_stopwords.txt"), root),
        "megathread_patterns": _resolve(p.get("megathread_patterns", "config/megathread_patterns.yaml"), root),
    }
    return paths


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Reddit climate-discourse preprocessing pipeline")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "preprocessing.yaml"))
    ap.add_argument("--input-dir", default=None, help="override raw input dir")
    ap.add_argument("--output-dir", default=None, help="override output base dir")
    ap.add_argument("--dry-run", action="store_true",
                    help="run transforms in memory; write logs+reports but no interim/processed")
    ap.add_argument("--force", action="store_true", help="recompute all steps, overwrite outputs")
    ap.add_argument("--resume", action="store_true",
                    help="resume after the last completed interim step (default behavior too)")
    ap.add_argument("--step", default=None,
                    help="run only this step (name or number, e.g. '06' or '06_clean_text')")
    ap.add_argument("--sample-per-file", type=int, default=None,
                    help="load at most N records per JSONL file (sampled validation run)")
    ap.add_argument("--quiet", action="store_true", help="less console output")
    return ap.parse_args(argv)


def _match_step(step_arg: str) -> int:
    """Return index into STEP_FILES for a step name or numeric prefix."""
    s = step_arg.strip()
    for i, f in enumerate(STEP_FILES):
        stem = f[:-3]
        if s == stem or s == stem.split("_")[0] or s == str(i + 1) or s == f"{i+1:02d}":
            return i
    raise SystemExit(f"Unknown --step '{step_arg}'. Valid: {[f[:-3] for f in STEP_FILES]}")


def _interim_dir_of(module):
    return getattr(module, "INTERIM_DIR", None)


def main(argv=None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    cfg = io_utils.load_config(config_path)

    ctx = Context()
    ctx.cfg = cfg
    ctx.config_path = config_path
    ctx.config_hash = io_utils.config_hash(config_path)
    ctx.dry_run = args.dry_run
    ctx.sample_per_file = args.sample_per_file
    ctx.paths = build_paths(cfg, args)
    ctx.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    ctx.run_timestamp = logging_utils.utcnow_iso()

    ctx.paths["logs_dir"].mkdir(parents=True, exist_ok=True)
    ctx.logger = logging_utils.setup_logging(ctx.paths["logs_dir"], verbose=not args.quiet)
    ctx.drop_logger = logging_utils.DropLogger(
        ctx.paths["logs_dir"] / "drop_reasons.jsonl", append=False)

    ctx.logger.info("=" * 70)
    ctx.logger.info(f"RUN {ctx.run_id} | dry_run={ctx.dry_run} | "
                    f"sample_per_file={ctx.sample_per_file} | force={args.force}")
    ctx.logger.info(f"input_dir = {ctx.paths['input_dir']}")
    ctx.logger.info(f"output_dir = {ctx.paths['output_dir']}")

    modules = [io_utils.load_step_module(_HERE / f) for f in STEP_FILES]

    df = None
    if args.step is not None:
        only = _match_step(args.step)
        start, end = only, only
        if only > 0:
            # Steps 11 and 12 do not write intermediate data.
            prev_dir = None
            for j in range(only - 1, -1, -1):
                d = _interim_dir_of(modules[j])
                if d is not None:
                    prev_dir = d
                    break
            if prev_dir is None or not io_utils.interim_exists(ctx.paths["interim_dir"], prev_dir):
                raise SystemExit(f"--step {args.step}: required upstream interim "
                                 f"'{prev_dir}' missing; run earlier steps first.")
            df = io_utils.read_interim(ctx.paths["interim_dir"], prev_dir)
    else:
        end = len(modules) - 1
        if args.force or ctx.dry_run:
            start = 0
        else:
            last_done = -1
            for i, m in enumerate(modules):
                d = _interim_dir_of(m)
                if d is not None and io_utils.interim_exists(ctx.paths["interim_dir"], d):
                    last_done = i
                else:
                    break
            start = last_done + 1
            if last_done >= 0:
                df = io_utils.read_interim(ctx.paths["interim_dir"],
                                           _interim_dir_of(modules[last_done]))
                ctx.logger.info(f"Resuming after step {STEP_FILES[last_done][:-3]} "
                                f"({len(df)} records loaded from interim)")

    status = "success"
    n_records = 0
    try:
        for i in range(start, end + 1):
            module = modules[i]
            df, timer = module.run(df, ctx)
            ctx.step_stats.append(timer.as_dict())
            n_records = timer.output_count
            d = _interim_dir_of(module)
            if d is not None and not ctx.dry_run:
                io_utils.write_interim(df, ctx.paths["interim_dir"], d)
        ctx.drop_logger.flush()
    except Exception as e:
        status = "failed"
        ctx.logger.exception(f"PIPELINE FAILED: {e}")
    finally:
        ctx.drop_logger.close()
        manifest = io_utils.build_manifest(
            run_id=ctx.run_id, timestamp=ctx.run_timestamp, config_path=config_path,
            cfg_hash=ctx.config_hash, input_dir=ctx.paths["input_dir"],
            output_dir=ctx.paths["output_dir"], repo_dir=PROJECT_ROOT,
            n_files_discovered=ctx.n_files_discovered, n_records_processed=n_records,
            random_seed=cfg.get("random_seed", 42), status=status,
            extra={
                "dry_run": ctx.dry_run,
                "sample_per_file": ctx.sample_per_file,
                "steps_run": [STEP_FILES[i][:-3] for i in range(start, end + 1)],
                "total_dropped": ctx.drop_logger.total_dropped,
                "step_stats": ctx.step_stats,
            },
        )
        io_utils.write_json(manifest, ctx.paths["logs_dir"] / "run_manifest.json")
        ctx.logger.info(f"RUN {ctx.run_id} finished with status={status}")

    return 0 if status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
