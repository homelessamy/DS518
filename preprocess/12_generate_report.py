"""Write preprocessing validation reports and summary tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import DS518.preprocess.io_utils as io_utils
from DS518.preprocess.logging_utils import StepTimer

STEP = "12_generate_report"


def _retention_table(df: pd.DataFrame) -> pd.DataFrame:
    g = (df.groupby(["document_type", "subreddit", "window"], observed=True)
           .size().reset_index(name="retained"))
    return g.sort_values(["document_type", "subreddit", "window"])


def _length_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "original_text_token_count": "raw",
        "structural_clean_token_count": "structural",
        "text_topic_token_count": "topic",
        "text_lexical_token_count": "lexical",
    }
    rows = []
    for by in [["document_type"], ["document_type", "subreddit"],
               ["document_type", "window"]]:
        for keys, grp in df.groupby(by, observed=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            base = dict(zip(by, keys))
            for col, label in cols.items():
                s = pd.to_numeric(grp[col], errors="coerce").dropna()
                if len(s) == 0:
                    continue
                rows.append({
                    **{"group_by": "+".join(by)}, **base,
                    "metric": label,
                    "mean": round(float(s.mean()), 2),
                    "median": float(s.median()),
                    "min": int(s.min()),
                    "max": int(s.max()),
                    "p25": float(s.quantile(0.25)),
                    "p75": float(s.quantile(0.75)),
                    "p95": float(s.quantile(0.95)),
                })
    return pd.DataFrame(rows)


def _monthly_counts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = (df.groupby(["year_month", "subreddit", "document_type"], observed=True)
           .size().reset_index(name="retained"))
    # Include absent months explicitly in coverage output.
    g["status"] = "observed"
    missing_rows = []
    for mm in cfg.get("corpus", {}).get("missing_months", []):
        if mm not in set(g["year_month"]):
            missing_rows.append({"year_month": mm, "subreddit": "(all)",
                                 "document_type": "(all)", "retained": 0,
                                 "status": "MISSING_NO_DATA"})
    if missing_rows:
        g = pd.concat([g, pd.DataFrame(missing_rows)], ignore_index=True)
    return g.sort_values(["year_month", "subreddit", "document_type"])


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        cfg = ctx.cfg
        reports_dir = Path(ctx.paths["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        rd = ctx.report_data
        low_cell = int(cfg.get("reporting", {}).get("low_cell_count_threshold", 200))

        # Core counts
        n_retained = len(df)
        n_posts_ret = int((df["document_type"] == "post").sum())
        n_comments_ret = int((df["document_type"] == "comment").sum())
        raw_loaded = rd.get("raw_loaded_count", 0)
        raw_posts = rd.get("post_count_validated", 0)
        raw_comments = rd.get("comment_count_validated", 0)

        overview = {
            "raw_loaded_records": raw_loaded,
            "validated_posts": raw_posts,
            "validated_comments": raw_comments,
            "retained_records": n_retained,
            "retained_posts": n_posts_ret,
            "retained_comments": n_comments_ret,
            "overall_retention_rate": round(n_retained / raw_loaded, 4) if raw_loaded else None,
            "expected_corpus": {
                "expected_posts": cfg.get("corpus", {}).get("expected_posts"),
                "expected_comments": cfg.get("corpus", {}).get("expected_comments"),
                "sampled_run": ctx.sample_per_file is not None,
                "sample_per_file": ctx.sample_per_file,
            },
        }

        # Retention and low-volume cells
        ret = _retention_table(df)
        low_cells = ret[ret["retained"] < low_cell]
        ret.to_csv(reports_dir / "retention_by_subreddit_window_type.csv", index=False)

        # Drop reasons
        drop_records = ctx.drop_logger.counts_as_records()
        step_inputs = {s["step"]: s["input_count"] for s in ctx.step_stats}
        for r in drop_records:
            r["pct_of_raw"] = (round(100 * r["count"] / raw_loaded, 3)
                               if raw_loaded else None)
            si = step_inputs.get(r["step"])
            r["pct_of_step_input"] = (round(100 * r["count"] / si, 3)
                                      if si else None)
        drop_df = pd.DataFrame(drop_records) if drop_records else pd.DataFrame(
            columns=["step", "reason_code", "count", "pct_of_raw", "pct_of_step_input"])
        drop_df.to_csv(reports_dir / "drop_reasons_by_step.csv", index=False)

        # Language
        lang_dist = rd.get("language_distribution", {})
        lang_df = pd.DataFrame(
            [{"language": k, "count": v} for k, v in sorted(
                lang_dist.items(), key=lambda kv: kv[1], reverse=True)]
        ) if lang_dist else pd.DataFrame(columns=["language", "count"])
        lang_df.to_csv(reports_dir / "language_distribution.csv", index=False)

        # Lengths
        length_df = _length_summary(df)
        length_df.to_csv(reports_dir / "document_length_summary.csv", index=False)

        # Deleted and removed text
        tc = rd.get("text_construction", {})
        delrem_rows = [{"metric": k, "count": v} for k, v in tc.items()]
        delrem_rows.append({"metric": "retained_with_deletion_flag",
                            "count": int(df["deletion_flag"].fillna(False).sum())
                            if "deletion_flag" in df else 0})
        pd.DataFrame(delrem_rows).to_csv(
            reports_dir / "deleted_removed_summary.csv", index=False)

        # Monthly coverage
        monthly = _monthly_counts(df, cfg)
        monthly.to_csv(reports_dir / "monthly_cell_counts.csv", index=False)

        # Post-only subreddits
        posts_by_sub = set(df.loc[df["document_type"] == "post", "subreddit"].unique())
        comments_by_sub = set(df.loc[df["document_type"] == "comment", "subreddit"].unique())
        posts_no_comments = sorted(posts_by_sub - comments_by_sub)

        report = {
            "run_id": ctx.run_id,
            "generated_at": ctx.run_timestamp,
            "dataset_overview": overview,
            "source_files": {
                "jsonl_files": len(rd.get("source_files", [])),
                "summary_files": rd.get("summary_files", []),
            },
            "retention_low_cell_warnings": low_cells.to_dict(orient="records"),
            "low_cell_count_threshold": low_cell,
            "drop_reasons_by_step": drop_records,
            "deleted_removed_summary": tc,
            "language_summary": rd.get("language_summary", {}),
            "language_distribution": lang_dist,
            "deduplication": {
                "duplicate_ids_removed": ctx.drop_logger.counts.get(
                    ("07_deduplicate", "DUPLICATE_ID"), 0),
                "exact_text_removed": ctx.drop_logger.counts.get(
                    ("07_deduplicate", "DUPLICATE_EXACT_TEXT"), 0),
                "near_duplicate": rd.get("near_dedup", {}),
            },
            "quality": rd.get("quality_summary", {}),
            "tracks": rd.get("track_summary", {}),
            "february_2022_gap": {
                "missing_months": cfg.get("corpus", {}).get("missing_months", []),
                "observed_months": rd.get("observed_months", []),
                "note": "February 2022 has no data by construction; never imputed.",
            },
            "subreddits_with_posts_but_no_comments": posts_no_comments,
            "high_volume_authors_flagged": len(rd.get("high_volume_authors", [])),
            "config_summary": {
                "config_path": str(ctx.config_path),
                "config_hash": ctx.config_hash,
                "random_seed": cfg.get("random_seed"),
                "langdetect_seed": cfg.get("langdetect_seed"),
                "spacy_model": cfg.get("tracks", {}).get("spacy_model"),
                "score_min": cfg.get("quality", {}).get("score_min"),
                "near_dedup_enabled": cfg.get("deduplication", {}).get(
                    "near_duplicate", {}).get("enabled"),
                "length_thresholds": cfg.get("quality", {}),
                "stopword_files": {
                    "reddit_stopwords": str(ctx.paths["reddit_stopwords"]),
                },
            },
            "step_stats": ctx.step_stats,
        }
        io_utils.write_json(report, reports_dir / "preprocessing_report.json")

        md = _render_markdown(report, ret, drop_df, length_df, monthly,
                              low_cells, posts_no_comments, cfg, ctx)
        (reports_dir / "preprocessing_report.md").write_text(md, encoding="utf-8")

        summaries_index = reports_dir / "collection_summaries_index.json"
        io_utils.write_json({"summary_files": rd.get("summary_files", [])},
                            summaries_index)

        ctx.logger.info(f"[{STEP}] wrote JSON + Markdown reports and "
                        f"{6} CSV summaries to {reports_dir}")
        timer.output_count = n_retained
    return df, timer


def _render_markdown(report, ret, drop_df, length_df, monthly, low_cells,
                     posts_no_comments, cfg, ctx) -> str:
    ov = report["dataset_overview"]
    L = []
    L.append("# Preprocessing Report")
    L.append("")
    L.append("**Securitisation of Climate Discourse on Reddit: A Computational "
             "Discourse Study of the Russia–Ukraine War, 2021–2022**")
    L.append("")
    L.append(f"- Run ID: `{report['run_id']}`")
    L.append(f"- Generated: {report['generated_at']}")
    L.append(f"- Config: `{report['config_summary']['config_path']}` "
             f"(sha256 `{report['config_summary']['config_hash'][:12]}…`)")
    if ov["expected_corpus"]["sampled_run"]:
        L.append("")
        L.append(f"> **NOTE: this is a SAMPLED validation run** "
                 f"(first {ov['expected_corpus']['sample_per_file']} records per file). "
                 f"Counts below are for the sample, not the full corpus.")
    L.append("")
    L.append("## 1. Dataset overview")
    L.append("")
    L.append("| Metric | Value |")
    L.append("|---|---:|")
    L.append(f"| Raw records loaded | {ov['raw_loaded_records']:,} |")
    L.append(f"| Validated posts | {ov['validated_posts']:,} |")
    L.append(f"| Validated comments | {ov['validated_comments']:,} |")
    L.append(f"| **Retained records** | **{ov['retained_records']:,}** |")
    L.append(f"| Retained posts | {ov['retained_posts']:,} |")
    L.append(f"| Retained comments | {ov['retained_comments']:,} |")
    rr = ov['overall_retention_rate']
    L.append(f"| Overall retention rate | {rr:.1%} |" if rr is not None else
             "| Overall retention rate | n/a |")
    L.append("")

    L.append("## 2. Retention by subreddit / window / document type")
    L.append("")
    L.append(ret.to_markdown(index=False))
    L.append("")
    if len(low_cells):
        L.append(f"**LOW_CELL_COUNT_WARNING** — {len(low_cells)} cell(s) below "
                 f"{report['low_cell_count_threshold']} retained docs:")
        L.append("")
        L.append(low_cells.to_markdown(index=False))
        L.append("")

    L.append("## 3. Drop reasons by step")
    L.append("")
    L.append(drop_df.to_markdown(index=False) if len(drop_df) else "_No records dropped._")
    L.append("")

    L.append("## 4. Deleted / removed content summary")
    L.append("")
    for k, v in report["deleted_removed_summary"].items():
        L.append(f"- {k}: {v:,}")
    L.append("")
    L.append("Deleted authors and deleted/removed text are flagged separately "
             "and are **not** auto-dropped; only unusable/too-short text is "
             "removed at the quality step.")
    L.append("")

    L.append("## 5. Monthly coverage and the February 2022 gap")
    L.append("")
    gap = report["february_2022_gap"]
    L.append(f"Expected-missing months: {', '.join(gap['missing_months'])}. "
             "These are represented explicitly as `MISSING_NO_DATA` rows in "
             "`monthly_cell_counts.csv` and were **never imputed**.")
    L.append("")
    observed = gap["observed_months"]
    L.append(f"Observed months: {', '.join(observed)}")
    L.append("")
    if "2022-02" not in observed:
        L.append("Confirmed: **February 2022 is absent** from the corpus "
                 "(gap between window 1 and window 2).")
    L.append("")

    L.append("## 6. Language detection")
    L.append("")
    ls = report["language_summary"]
    if ls:
        L.append(f"- Detector: langdetect (seed={cfg.get('langdetect_seed')}, "
                 "confidence = top language probability)")
        L.append(f"- Successfully detected: {ls.get('detected_ok', 0):,}")
        L.append(f"- Non-English dropped: {ls.get('non_english_dropped', 0):,}")
        L.append(f"- Too short to detect reliably: {ls.get('too_short', 0):,}")
        L.append(f"- Detection errors: {ls.get('errors', 0):,}")
    L.append("")
    if report["language_distribution"]:
        L.append("Top detected languages: " + ", ".join(
            f"{k}={v}" for k, v in list(sorted(
                report['language_distribution'].items(),
                key=lambda kv: kv[1], reverse=True))[:10]))
    L.append("")

    L.append("## 7. Document length summary")
    L.append("")
    L.append("Full breakdown in `document_length_summary.csv`. Overall by "
             "document type:")
    L.append("")
    overall_len = length_df[length_df["group_by"] == "document_type"] \
        if len(length_df) else length_df
    if len(overall_len):
        overall_len = overall_len.drop(columns=["group_by"]).dropna(axis=1, how="all")
        L.append(overall_len.to_markdown(index=False))
    L.append("")

    L.append("## 8. Deduplication")
    L.append("")
    dd = report["deduplication"]
    L.append(f"- Duplicate IDs removed: {dd['duplicate_ids_removed']:,}")
    L.append(f"- Exact text duplicates removed: {dd['exact_text_removed']:,}")
    nd = dd["near_duplicate"]
    if nd.get("enabled") and nd.get("ran"):
        L.append(f"- Near-duplicates removed: {nd.get('removed', 0):,} "
                 f"(Jaccard ≥ {nd.get('jaccard_threshold')})")
    else:
        L.append(f"- **Near-duplicate detection: SKIPPED** ({nd.get('reason', 'disabled')}).")
    L.append("")

    L.append("## 9. Configuration summary")
    L.append("")
    cs = report["config_summary"]
    L.append(f"- Random seed: {cs['random_seed']}; langdetect seed: {cs['langdetect_seed']}")
    L.append(f"- spaCy model: `{cs['spacy_model']}`")
    L.append(f"- Score filtering: {'ENABLED (score_min=' + str(cs['score_min']) + ')' if cs['score_min'] is not None else '**DISABLED** (default — controversial content retained)'}")
    L.append(f"- Near-deduplication enabled: {cs['near_dedup_enabled']}")
    thr = cs["length_thresholds"]
    L.append(f"- Length thresholds: title-only post ≥ {thr.get('min_title_tokens')} tok, "
             f"selfpost ≥ {thr.get('min_selfpost_tokens')} tok, "
             f"comment ≥ {thr.get('min_comment_tokens')} tok")
    L.append("")

    L.append("## 10. Warnings")
    L.append("")
    if posts_no_comments:
        L.append(f"- Subreddits with posts but no comments (expected): "
                 f"{', '.join(posts_no_comments)}")
    L.append(f"- High-volume authors flagged for review (not dropped): "
             f"{report['high_volume_authors_flagged']}")
    if report["language_summary"]:
        pass
    L.append("")
    L.append("---")
    L.append("")
    L.append("### Output tracks")
    L.append("")
    L.append("Each retained document has metadata plus three parallel text tracks:")
    L.append("- `text_transformer` — casing/punctuation/emoji preserved "
             "(frame/sentiment models)")
    L.append("- `text_topic` — lowercased + lemmatized, stopwords kept (STM/topic models)")
    L.append("- `text_lexical` — lemmatized, stopwords removed (MFD / keyword scoring)")
    L.append("")
    return "\n".join(L)
