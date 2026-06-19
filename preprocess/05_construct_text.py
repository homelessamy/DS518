"""Construct raw document text and body-status fields."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.text_utils as text_utils
from DS518.preprocess.logging_utils import StepTimer

STEP = "05_construct_text"
INTERIM_DIR = "text_constructed"


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        df = df.copy()
        join = ctx.cfg.get("text_construction", {}).get("post_join", ". ")

        is_post = df["document_type"] == "post"
        is_comment = df["document_type"] == "comment"

        title = df.get("title")
        selftext = df.get("selftext")
        body = df.get("body")

        raw_texts = []
        selftext_blank = []
        selftext_delrem = []
        selftext_status = []
        body_delrem = []
        body_status = []

        titles = title.tolist() if title is not None else [None] * len(df)
        selftexts = selftext.tolist() if selftext is not None else [None] * len(df)
        bodies = body.tolist() if body is not None else [None] * len(df)
        dtypes = df["document_type"].tolist()

        for i in range(len(df)):
            dt = dtypes[i]
            if dt == "post":
                t = titles[i] if isinstance(titles[i], str) else ("" if titles[i] is None else str(titles[i]))
                st = selftexts[i]
                blank = text_utils.is_blank(st)
                delrem = text_utils.is_deleted_removed(st)
                selftext_blank.append(blank)
                selftext_delrem.append(delrem)
                if blank:
                    selftext_status.append("blank")
                elif delrem:
                    selftext_status.append("deleted_removed")
                else:
                    selftext_status.append("present")
                if blank or delrem:
                    raw_texts.append(t.strip())
                else:
                    raw_texts.append((t.strip() + join + str(st).strip()).strip())
                body_delrem.append(pd.NA)
                body_status.append(None)
            else:  # comment
                b = bodies[i]
                delrem = text_utils.is_deleted_removed(b)
                blank = text_utils.is_blank(b)
                body_delrem.append(delrem)
                if blank:
                    body_status.append("blank")
                elif delrem:
                    body_status.append("deleted_removed")
                else:
                    body_status.append("present")
                raw_texts.append("" if (b is None or not isinstance(b, str)) else b.strip())
                selftext_blank.append(pd.NA)
                selftext_delrem.append(pd.NA)
                selftext_status.append(None)

        df["document_text_raw"] = raw_texts
        df["selftext_blank_flag"] = pd.array(selftext_blank, dtype="boolean")
        df["selftext_deleted_removed_flag"] = pd.array(selftext_delrem, dtype="boolean")
        df["selftext_status"] = selftext_status
        df["body_deleted_removed_flag"] = pd.array(body_delrem, dtype="boolean")
        df["body_status"] = body_status

        df["deletion_flag"] = (
            df["selftext_deleted_removed_flag"].fillna(False)
            | df["body_deleted_removed_flag"].fillna(False)
        )
        df["original_text_token_count"] = df["document_text_raw"].map(text_utils.token_count)

        ctx.report_data.setdefault("text_construction", {})
        ctx.report_data["text_construction"] = {
            "posts_selftext_blank": int(df["selftext_blank_flag"].fillna(False).sum()),
            "posts_selftext_deleted_removed": int(df["selftext_deleted_removed_flag"].fillna(False).sum()),
            "comments_body_deleted_removed": int(df["body_deleted_removed_flag"].fillna(False).sum()),
            "posts_with_deleted_author": int(((df["document_type"] == "post") & df["author_deleted_flag"]).sum()),
            "comments_with_deleted_author": int(((df["document_type"] == "comment") & df["author_deleted_flag"]).sum()),
        }

        timer.output_count = len(df)
        timer.dropped_count = 0
    return df, timer
