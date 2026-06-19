"""Remove duplicate IDs and exact duplicate text."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.schemas as schemas
from DS518.preprocess.logging_utils import StepTimer

STEP = "07_deduplicate"
INTERIM_DIR = "deduplicated"


def _stable_earliest_first(df: pd.DataFrame) -> pd.DataFrame:
    """Order so the earliest-by-created_utc record sorts first (ties: orig order)."""
    df = df.copy()
    df["_orig_order"] = range(len(df))
    df["_sort_cu"] = df["created_utc"].fillna(-1)
    return df.sort_values(["_sort_cu", "_orig_order"], kind="mergesort")


def _near_duplicate(df: pd.DataFrame, ctx, timer) -> pd.DataFrame:
    cfg = ctx.cfg.get("deduplication", {}).get("near_duplicate", {})
    try:
        from datasketch import MinHash, MinHashLSH
    except Exception:
        timer.warn("datasketch not installed -- near-duplicate detection skipped")
        ctx.report_data["near_dedup"] = {"enabled": True, "ran": False,
                                         "reason": "datasketch unavailable"}
        return df

    threshold = float(cfg.get("jaccard_threshold", 0.90))
    num_perm = int(cfg.get("minhash_permutations", 128))
    k = int(cfg.get("shingle_size", 5))

    drop_idx: list = []

    def shingles(text: str):
        toks = text.split()
        if len(toks) < k:
            return {text} if text else set()
        return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}

    ordered = _stable_earliest_first(df)
    for _, cell in ordered.groupby(["document_type", "subreddit", "window"],
                                   dropna=False, sort=False):
        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        for idx, text in zip(cell.index, cell["document_text_clean_structural"].fillna("")):
            sh = shingles(text)
            if not sh:
                continue
            mh = MinHash(num_perm=num_perm)
            for s in sh:
                mh.update(s.encode("utf-8"))
            if lsh.query(mh):  # a near-duplicate of an earlier-kept record exists
                drop_idx.append(idx)
            else:
                lsh.insert(str(idx), mh)

    if drop_idx:
        dropped = df.loc[drop_idx]
        ctx.drop_logger.log_many_from_frame(
            dropped, step=STEP, reason_code=schemas.NEAR_DUPLICATE,
            message=f"MinHash Jaccard>={threshold}")
        timer.drop_reasons[schemas.NEAR_DUPLICATE] = len(drop_idx)
    ctx.report_data["near_dedup"] = {
        "enabled": True, "ran": True, "removed": len(drop_idx),
        "jaccard_threshold": threshold,
    }
    return df.drop(index=drop_idx)


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        dcfg = ctx.cfg.get("deduplication", {})
        df = df.copy()

        # Duplicate IDs within each document type.
        if dcfg.get("dedupe_ids", True):
            ordered = _stable_earliest_first(df)
            dup_mask = ordered.duplicated(subset=["document_type", "id"], keep="first")
            drop_ids_idx = ordered.index[dup_mask]
            if len(drop_ids_idx):
                ctx.drop_logger.log_many_from_frame(
                    df.loc[drop_ids_idx], step=STEP, reason_code=schemas.DUPLICATE_ID,
                    message="duplicate id within document_type")
                timer.drop_reasons[schemas.DUPLICATE_ID] = int(len(drop_ids_idx))
            df = df.drop(index=drop_ids_idx)

        # Exact text duplicates within type, subreddit, and window.
        if dcfg.get("dedupe_exact_text", True):
            ordered = _stable_earliest_first(df)
            dup_mask = ordered.duplicated(
                subset=["document_type", "subreddit", "window",
                        "document_text_clean_structural"], keep="first")
            drop_txt_idx = ordered.index[dup_mask]
            if len(drop_txt_idx):
                ctx.drop_logger.log_many_from_frame(
                    df.loc[drop_txt_idx], step=STEP,
                    reason_code=schemas.DUPLICATE_EXACT_TEXT,
                    message="exact duplicate cleaned text within cell")
                timer.drop_reasons[schemas.DUPLICATE_EXACT_TEXT] = int(len(drop_txt_idx))
            df = df.drop(index=drop_txt_idx)

        ncfg = dcfg.get("near_duplicate", {})
        if ncfg.get("enabled", False):
            df = _near_duplicate(df, ctx, timer)
        else:
            ctx.report_data["near_dedup"] = {"enabled": False, "ran": False,
                                             "reason": "disabled in config"}
            timer.warn("near-duplicate detection DISABLED (default) -- reported as skipped")

        df = df.drop(columns=[c for c in ("_orig_order", "_sort_cu") if c in df.columns])

        timer.output_count = len(df)
        timer.dropped_count = timer.input_count - timer.output_count
    return df, timer
