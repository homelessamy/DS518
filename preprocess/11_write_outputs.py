"""Validate and write partitioned metadata and text tracks."""
from __future__ import annotations

import numpy as np
import pandas as pd

import DS518.preprocess.io_utils as io_utils
import DS518.preprocess.schemas as schemas
from DS518.preprocess.logging_utils import StepTimer

STEP = "11_write_outputs"


def _assert(cond: bool, msg: str):
    if not cond:
        raise AssertionError(msg)


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        df = df.copy()
        cfg = ctx.cfg
        partition_by = cfg.get("storage", {}).get("partition_by",
                                                  ["document_type", "subreddit", "window"])

        # Validate invariants before writing any output.
        _assert(len(df) > 0, "Output count is zero -- aborting (no retained records).")
        dup = df.duplicated(subset=["document_type", "id"]).sum()
        _assert(dup == 0, f"{dup} non-unique id(s) within document_type after pipeline.")

        major = cfg.get("corpus", {}).get("major_subreddits", [])
        windows = cfg.get("corpus", {}).get("windows", [])
        present_subs = set(df["subreddit"].unique())
        present_wins = set(df["window"].unique())
        for s in major:
            if s not in present_subs:
                timer.warn(f"major subreddit '{s}' has zero retained records")
        for w in windows:
            if w not in present_wins:
                timer.warn(f"window '{w}' has zero retained records")

        for col in ["text_transformer", "text_topic", "text_lexical"]:
            n_null = int(df[col].isna().sum())
            _assert(n_null == 0, f"{n_null} retained record(s) have NULL {col}.")

        df["score_percentile_within_subreddit_month"] = (
            df.groupby(["subreddit", "year_month"])["score"]
              .rank(pct=True, method="average")
        ).astype("float")

        meta_cols = [c for c in schemas.METADATA_OUTPUT_COLUMNS]
        for c in meta_cols:
            if c not in df.columns:
                df[c] = pd.NA
        meta = df[meta_cols].copy()

        processed_dir = ctx.paths["processed_dir"]

        if ctx.dry_run:
            ctx.logger.info(f"[{STEP}] DRY-RUN: would write {len(meta)} metadata rows "
                            f"and 3 text tracks partitioned by {partition_by}")
            timer.output_count = len(meta)
            ctx.report_data["written"] = {"dry_run": True, "rows": len(meta)}
            return df, timer

        n_meta = io_utils.write_partitioned(
            meta, processed_dir / "metadata", meta_cols, partition_by, force=True)

        track_files = {}
        for track, col in [("text_transformer", "text_transformer"),
                           ("text_topic", "text_topic"),
                           ("text_lexical", "text_lexical")]:
            cols = ["id"] + partition_by + [col]
            n = io_utils.write_partitioned(
                df, processed_dir / track, cols, partition_by, force=True)
            track_files[track] = n

        meta_back = io_utils.read_partitioned(processed_dir / "metadata")
        _assert(len(meta_back) == len(meta),
                f"metadata read-back {len(meta_back)} != written {len(meta)}")
        for track in ["text_transformer", "text_topic", "text_lexical"]:
            t_back = io_utils.read_partitioned(processed_dir / track)
            _assert(len(t_back) == len(meta),
                    f"{track} rows {len(t_back)} != metadata rows {len(meta)}")
            merged = meta_back[["id"]].merge(t_back[["id"]], on="id", how="inner")
            _assert(len(merged) == len(meta),
                    f"{track} cannot be joined to metadata by id "
                    f"(joined {len(merged)} of {len(meta)})")

        timer.output_count = len(meta)
        ctx.report_data["written"] = {
            "dry_run": False,
            "metadata_partitions": n_meta,
            "track_partitions": track_files,
            "total_retained": len(meta),
        }
        ctx.logger.info(f"[{STEP}] wrote {len(meta)} records across "
                        f"{n_meta} metadata partitions")
    return df, timer
