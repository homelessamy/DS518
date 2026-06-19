"""Validate raw fields and infer document type."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.schemas as schemas
from DS518.preprocess.logging_utils import StepTimer

STEP = "02_validate_schema"
INTERIM_DIR = "validated_records"


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        keep_mask = []
        doc_types = []

        records = df.to_dict(orient="records")
        drop_buckets: dict[str, list[dict]] = {}
        for rec in records:
            result = schemas.validate_record(rec)
            doc_types.append(result.document_type)
            keep_mask.append(result.ok)
            if not result.ok:
                drop_buckets.setdefault(result.reason_code, []).append({
                    "id": rec.get("id"),
                    "document_type": result.document_type,
                    "subreddit": rec.get("subreddit"),
                    "window": rec.get("_window"),
                    "created_utc": rec.get("created_utc"),
                    "message": result.message,
                })

        df = df.copy()
        df["document_type"] = doc_types
        out = df[pd.Series(keep_mask, index=df.index)].copy()

        for rc, items in drop_buckets.items():
            for it in items:
                ctx.drop_logger.log(
                    record_id=it["id"], document_type=it["document_type"],
                    subreddit=it["subreddit"], window=it["window"],
                    created_utc=it["created_utc"], step=STEP, reason_code=rc,
                    message=it["message"] or "",
                )
            timer.drop_reasons[rc] = len(items)

        timer.output_count = len(out)
        timer.dropped_count = timer.input_count - timer.output_count

        # A mostly invalid file usually indicates the wrong source schema.
        if timer.input_count > 0:
            missing_rate = timer.drop_reasons.get(schemas.FIELD_MISSING, 0) / timer.input_count
            if missing_rate > 0.5:
                raise RuntimeError(
                    f"{missing_rate:.0%} of records dropped for FIELD_MISSING -- "
                    "schema likely wrong; aborting."
                )
        ctx.report_data["post_count_validated"] = int((out["document_type"] == "post").sum())
        ctx.report_data["comment_count_validated"] = int((out["document_type"] == "comment").sum())
    return out, timer
