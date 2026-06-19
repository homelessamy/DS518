"""Filter configured bot accounts and flag high-volume authors for review."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.io_utils as io_utils
import DS518.preprocess.schemas as schemas
from DS518.preprocess.logging_utils import StepTimer

STEP = "04_filter_bots_spam"
INTERIM_DIR = "bot_filtered"


def _load_blocklist(ctx) -> set[str]:
    names: set[str] = set()
    cfg = ctx.cfg.get("bots", {})
    if cfg.get("drop_automoderator", True):
        names.add("automoderator")
    if cfg.get("use_blocklist", True):
        path = ctx.paths.get("bot_blocklist")
        if path and path.exists():
            data = io_utils.load_config(path) or {}
            for n in data.get("blocklist", []) or []:
                names.add(str(n).strip().lower())
    return names


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        df = df.copy()
        blocklist = _load_blocklist(ctx)
        author_lower = df["author"].fillna("").astype(str).str.strip().str.lower()

        is_automod = author_lower == "automoderator"
        is_blocked = author_lower.isin(blocklist) & ~is_automod

        for mask, rc in [(is_automod, schemas.BOT_AUTOMODERATOR),
                         (is_blocked, schemas.BOT_BLOCKLIST)]:
            n = int(mask.sum())
            if n:
                ctx.drop_logger.log_many_from_frame(
                    df[mask], step=STEP, reason_code=rc,
                    message="author on bot blocklist",
                )
                timer.drop_reasons[rc] = n

        drop_mask = is_automod | is_blocked
        out = df[~drop_mask].copy()

        bcfg = ctx.cfg.get("bots", {})
        if bcfg.get("high_volume_author_review", True):
            min_n = bcfg.get("high_volume_author_min_records", 200)
            grp = out.groupby("author", dropna=False)
            review = grp.agg(
                n_records=("id", "size"),
                n_subreddits=("subreddit", "nunique"),
                n_windows=("window", "nunique"),
                median_score=("score", "median"),
            ).reset_index()
            review = review[review["n_records"] >= min_n].sort_values(
                "n_records", ascending=False)
            ctx.report_data["high_volume_authors"] = review.to_dict(orient="records")
            timer.warn(f"{len(review)} author(s) with >= {min_n} records "
                       "flagged for review (not dropped)")

        timer.output_count = len(out)
        timer.dropped_count = timer.input_count - timer.output_count
    return out, timer
