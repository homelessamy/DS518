"""Normalize timestamps, author fields, and collection-window metadata."""
from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd

import DS518.preprocess.io_utils as io_utils
from DS518.preprocess.logging_utils import StepTimer

STEP = "03_normalize_metadata"
INTERIM_DIR = "normalized_records"

# Corpus origin month for the uniform month bin (2021-09 == bin 0).
_BIN_ORIGIN = (2021, 9)


def _month_bin(year: int, month: int) -> int:
    return (year - _BIN_ORIGIN[0]) * 12 + (month - _BIN_ORIGIN[1])


def _is_deleted_author(author) -> bool:
    if author is None:
        return True
    return str(author).strip().lower() in ("[deleted]", "[removed]", "")


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        df = df.copy()

        df["window"] = df["_window"]
        df["window_start"] = df["_window_start"]
        df["window_end"] = df["_window_end"]

        cu = pd.to_numeric(df["created_utc"], errors="coerce").astype("Int64")
        df["created_utc"] = cu
        dt = pd.to_datetime(cu.astype("float"), unit="s", utc=True, errors="coerce")
        df["created_datetime_utc"] = dt
        df["year"] = dt.dt.year.astype("Int64")
        df["month"] = dt.dt.month.astype("Int64")
        df["year_month"] = dt.dt.strftime("%Y-%m")
        df["uniform_month_bin"] = [
            (_month_bin(int(y), int(m)) if pd.notna(y) and pd.notna(m) else pd.NA)
            for y, m in zip(df["year"], df["month"])
        ]
        df["uniform_month_bin"] = df["uniform_month_bin"].astype("Int64")

        df["author_deleted_flag"] = df["author"].map(_is_deleted_author)
        df["score"] = pd.to_numeric(df["score"], errors="coerce").astype("Int64")
        if "distinguished" not in df.columns:
            df["distinguished"] = None

        patterns = (io_utils.load_config(ctx.paths["megathread_patterns"])
                    if ctx.paths.get("megathread_patterns")
                    and ctx.paths["megathread_patterns"].exists() else {})
        regexes = [re.compile(p, re.IGNORECASE) for p in patterns.get("patterns", [])]

        def _is_megathread(row) -> bool:
            text = row.get("title") if row.get("document_type") == "post" else row.get("body")
            if not isinstance(text, str):
                return False
            first_line = text.splitlines()[0] if text else ""
            return any(rx.search(first_line) for rx in regexes)

        df["megathread_flag"] = df.apply(_is_megathread, axis=1) if regexes else False

        # February 2022 is outside the collection windows.
        observed_months = set(df["year_month"].dropna().unique())
        for missing in ctx.cfg.get("corpus", {}).get("missing_months", []):
            if missing in observed_months:
                timer.warn(f"Expected-missing month {missing} unexpectedly present in data")
            else:
                ctx.logger.info(f"[{STEP}] confirmed gap: {missing} absent from corpus")
        ctx.report_data["observed_months"] = sorted(observed_months)

        timer.output_count = len(df)
        timer.dropped_count = 0
    return df, timer
