"""Apply configured text-length and score thresholds."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.schemas as schemas
import DS518.preprocess.text_utils as text_utils
from DS518.preprocess.logging_utils import StepTimer

STEP = "09_quality_filter"
INTERIM_DIR = "quality_filtered"


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        qcfg = ctx.cfg.get("quality", {})
        min_title = int(qcfg.get("min_title_tokens", 5))
        min_self = int(qcfg.get("min_selfpost_tokens", 15))
        min_comment = int(qcfg.get("min_comment_tokens", 3))
        drop_delrem = bool(qcfg.get("drop_deleted_removed_text", True))
        score_min = qcfg.get("score_min", None)

        df = df.copy()
        tok = df["document_text_clean_structural"].fillna("").map(text_utils.token_count)
        df["_clean_tok"] = tok

        is_post = df["document_type"] == "post"
        is_comment = df["document_type"] == "comment"
        has_selftext = df.get("selftext_status").eq("present") if "selftext_status" in df else False

        delrem = df["deletion_flag"].fillna(False)
        blank = df["document_text_clean_structural"].map(text_utils.is_blank)

        reason = pd.Series([None] * len(df), index=df.index, dtype=object)

        if drop_delrem:
            unusable_delrem = delrem & blank
            reason[unusable_delrem & reason.isna()] = schemas.TEXT_DELETED_REMOVED

        reason[blank & reason.isna()] = schemas.TEXT_BLANK

        short_title_post = is_post & ~has_selftext & (tok < min_title)
        short_selfpost = is_post & has_selftext & (tok < min_self)
        short_comment = is_comment & (tok < min_comment)
        reason[short_title_post & reason.isna()] = schemas.SHORT_TITLE_ONLY_POST
        reason[short_selfpost & reason.isna()] = schemas.SHORT_SELFPOST
        reason[short_comment & reason.isna()] = schemas.SHORT_COMMENT

        score_enabled = score_min is not None
        if score_enabled:
            low_score = df["score"].fillna(0) < int(score_min)
            reason[low_score & reason.isna()] = schemas.LOW_SCORE

        drop_mask = reason.notna()
        for rc in reason.dropna().unique():
            sel = reason == rc
            ctx.drop_logger.log_many_from_frame(
                df[sel], step=STEP, reason_code=rc, message="quality/length filter")
            timer.drop_reasons[rc] = int(sel.sum())

        out = df[~drop_mask].drop(columns=["_clean_tok"]).copy()

        ctx.report_data["quality_summary"] = {
            "score_filtering_enabled": score_enabled,
            "score_min": score_min,
            "thresholds": {
                "min_title_tokens": min_title,
                "min_selfpost_tokens": min_self,
                "min_comment_tokens": min_comment,
            },
        }
        if not score_enabled:
            timer.warn("score filtering DISABLED (default) -- reported in config summary")

        timer.output_count = len(out)
        timer.dropped_count = timer.input_count - timer.output_count
    return out, timer
