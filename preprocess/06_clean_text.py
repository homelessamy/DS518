"""Clean document structure and derive text-format flags."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.text_utils as text_utils
from DS518.preprocess.logging_utils import StepTimer

STEP = "06_clean_text"
INTERIM_DIR = "structurally_cleaned"


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        df = df.copy()
        ccfg = ctx.cfg.get("cleaning", {})
        url_token = ccfg.get("url_token", text_utils.URL_TOKEN)
        do_md = ccfg.get("strip_markdown", True)

        raw = df["document_text_raw"].fillna("").astype(str)

        df["contains_url_flag"] = raw.map(text_utils.contains_url)
        df["contains_markdown_flag"] = raw.map(text_utils.contains_markdown)
        df["contains_blockquote_flag"] = raw.map(text_utils.contains_blockquote)
        df["contains_edit_marker_flag"] = raw.map(text_utils.contains_edit_marker)

        clean = raw.map(lambda t: text_utils.clean_structural(
            t, url_token=url_token, do_strip_markdown=do_md))
        df["document_text_clean_structural"] = clean

        is_comment = df["document_type"] == "comment"
        no_quotes = clean.copy()
        # Raw line breaks are needed to remove multiline quotes correctly.
        if is_comment.any():
            cm_idx = df.index[is_comment]
            nq = df.loc[cm_idx, "document_text_raw"].fillna("").astype(str).map(
                lambda t: text_utils.clean_structural(
                    text_utils.remove_blockquotes(t),
                    url_token=url_token, do_strip_markdown=do_md))
            no_quotes.loc[cm_idx] = nq
        df["document_text_no_quotes"] = no_quotes

        df["structural_clean_token_count"] = clean.map(text_utils.token_count)

        timer.output_count = len(df)
        timer.dropped_count = 0
    return df, timer
