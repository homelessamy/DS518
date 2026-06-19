"""Load raw JSONL records and attach source provenance."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import DS518.preprocess.schemas as schemas
from DS518.preprocess.logging_utils import StepTimer

STEP = "01_load_jsonl"
INTERIM_DIR = "loaded_records"

# Union of fields we keep from raw records (everything the spec references).
_KEEP_FIELDS = sorted(set(schemas.POST_EXPECTED_FIELDS) | set(schemas.COMMENT_EXPECTED_FIELDS))


def discover_jsonl(input_dir: Path) -> list[Path]:
    return sorted(Path(input_dir).rglob("*.jsonl"))


def discover_summaries(input_dir: Path) -> list[Path]:
    return sorted(Path(input_dir).rglob("*.json"))


def run(df, ctx):
    input_dir = Path(ctx.paths["input_dir"])
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        files = discover_jsonl(input_dir)
        summaries = discover_summaries(input_dir)
        ctx.report_data["source_files"] = [str(p) for p in files]
        ctx.report_data["summary_files"] = [str(p) for p in summaries]
        ctx.n_files_discovered = len(files)

        if not files:
            raise RuntimeError(f"No raw JSONL files found under {input_dir!r} -- aborting.")

        ctx.logger.info(f"[{STEP}] discovered {len(files)} jsonl files, "
                        f"{len(summaries)} summary json files")

        sample_per_file = ctx.sample_per_file  # None or int
        rows = []
        malformed = 0
        for fpath in files:
            size_bytes = fpath.stat().st_size
            kept_this_file = 0
            with open(fpath, "r", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    if sample_per_file is not None and kept_this_file >= sample_per_file:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as e:
                        malformed += 1
                        ctx.drop_logger.log(
                            record_id=None, document_type=None, subreddit=None,
                            window=None, created_utc=None, step=STEP,
                            reason_code=schemas.MALFORMED_JSON,
                            message=f"{fpath.name}:{lineno}: {e}",
                        )
                        continue
                    row = {k: rec.get(k) for k in _KEEP_FIELDS}
                    row["source_file"] = str(fpath.relative_to(input_dir.parent)
                                              if input_dir.parent in fpath.parents
                                              else fpath)
                    row["source_line_number"] = lineno
                    row["source_file_size_bytes"] = size_bytes
                    rows.append(row)
                    kept_this_file += 1

        out = pd.DataFrame(rows, columns=_KEEP_FIELDS +
                           ["source_file", "source_line_number", "source_file_size_bytes"])

        timer.input_count = len(rows) + malformed
        timer.output_count = len(out)
        timer.dropped_count = malformed
        if malformed:
            timer.drop_reasons[schemas.MALFORMED_JSON] = malformed
            timer.warn(f"{malformed} malformed JSON line(s) skipped")
        else:
            ctx.logger.info(f"[{STEP}] 0 malformed JSON lines (as expected)")

        ctx.report_data["raw_loaded_count"] = len(out)
    return out, timer
