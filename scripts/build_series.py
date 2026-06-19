#!/usr/bin/env python3
"""Aggregate document scores into monthly H1-H4 analysis series."""
from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

CLIMATE_SUBREDDITS = ["climate", "climatechange", "environment", "sustainability"]
H3_FRAMES = ["scientific", "energy_geopolitical", "ethical_moral", "economic",
             "lifestyle_behavioural"]
BREAK_TIME_INDEX = 6
MIN_CELL_WARN = 200


def _year_month(created_utc: int) -> str:
    d = dt.datetime.fromtimestamp(int(created_utc), tz=dt.timezone.utc)
    return f"{d.year:04d}-{d.month:02d}"


def build(out_dir: Path, log: C.JsonLogger):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    frame_cols = [f"frame_{f}" for f in H3_FRAMES] + ["frame_no_frame"]
    cols = (["doc_id", "document_type", "subreddit", "time_index", "created_utc",
             "climate_relevance"] + frame_cols)
    df = pq.read_table("data/processed/frames/frame_scores.parquet", columns=cols).to_pandas()
    df = df[df.subreddit.isin(CLIMATE_SUBREDDITS)].copy()
    log.info("loaded", n_docs=len(df), subreddits=CLIMATE_SUBREDDITS)

    df["year_month"] = df["created_utc"].map(_year_month)

    h2_aggs = {}
    sent_p = C.resolve("data/processed/sentiment_scores/sentiment_scores.parquet")
    if sent_p.exists():
        s = pq.read_table(sent_p, columns=["doc_id", "polarity"]).to_pandas()
        df = df.merge(s, on="doc_id", how="left")
        h2_aggs["sentiment_polarity_mean"] = ("polarity", "mean")
        log.info("merged_sentiment", matched=int(df["polarity"].notna().sum()))
    stance_p = C.resolve("data/processed/stance_scores/stance_scores.parquet")
    if stance_p.exists():
        stance_available = pq.read_schema(stance_p).names
        stance_cols = ["doc_id", "stance_score"]
        if "stance_score_sens" in stance_available:
            stance_cols.append("stance_score_sens")
        st = pq.read_table(stance_p, columns=stance_cols).to_pandas()
        df = df.merge(st, on="doc_id", how="left")
        h2_aggs["stance_score_mean"] = ("stance_score", "mean")
        if "stance_score_sens" in st:
            h2_aggs["stance_score_sens_mean"] = ("stance_score_sens", "mean")
        log.info("merged_stance", matched=int(df["stance_score"].notna().sum()))

    mfd_p = C.resolve("data/processed/lexical_scores/mfd2_scores.parquet")
    if mfd_p.exists():
        foundations = ["care", "fairness", "loyalty", "authority", "sanctity"]
        sc = [f"{f}.{v}_score" for f in foundations for v in ("virtue", "vice")]
        m = pq.read_table(mfd_p, columns=["doc_id"] + sc).to_pandas()
        for f in foundations:
            m[f"mfd_{f}_virtue"] = m[f"{f}.virtue_score"].fillna(0)
            m[f"mfd_{f}_vice"] = m[f"{f}.vice_score"].fillna(0)
            m[f"mfd_{f}"] = m[f"mfd_{f}_virtue"] + m[f"mfd_{f}_vice"]
        m["mfd_individualising"] = m["mfd_care"] + m["mfd_fairness"]
        m["mfd_binding"] = m["mfd_loyalty"] + m["mfd_authority"] + m["mfd_sanctity"]
        mfd_cols = [f"mfd_{f}" for f in foundations] + ["mfd_individualising", "mfd_binding"]
        split_cols = [f"mfd_{f}_{v}" for f in foundations for v in ("virtue", "vice")]
        df = df.merge(m[["doc_id"] + mfd_cols + split_cols], on="doc_id", how="left")
        for c in mfd_cols:
            h2_aggs[f"{c}_mean"] = (c, "mean")
        for c in split_cols:
            h2_aggs[f"{c}_mean"] = (c, "mean")
        log.info("merged_mfd", matched=int(df["mfd_care"].notna().sum()),
                 foundations=mfd_cols, split_columns=split_cols)

    g = df.groupby(["document_type", "subreddit", "time_index"], observed=True)
    agg = g.agg(
        year_month=("year_month", "first"),
        n_docs=("doc_id", "size"),
        climate_relevance_mean=("climate_relevance", "mean"),
        climate_mass_sum=("climate_relevance", "sum"),
        **{f"{c}_sum": (c, "sum") for c in frame_cols},
        **h2_aggs,
    ).reset_index()

    denom = agg["climate_mass_sum"].to_numpy()
    safe = denom > 0
    for f in H3_FRAMES + ["no_frame"]:
        share = np.full(len(agg), np.nan)
        share[safe] = agg[f"frame_{f}_sum"].to_numpy()[safe] / denom[safe]
        agg[f"{f}_share"] = share
    share_cols = [f"{f}_share" for f in H3_FRAMES] + ["no_frame_share"]
    ssum = agg[share_cols].sum(axis=1).to_numpy()
    dev = np.nanmax(np.abs(ssum[safe] - 1.0)) if safe.any() else 0.0
    if dev > 1e-6:
        raise ValueError(f"frame shares + no_frame do not sum to 1 within climate mass (dev {dev:.2e})")

    agg["low_cell_flag"] = agg["n_docs"] < MIN_CELL_WARN

    counts = (df.groupby(["subreddit", "time_index", "document_type"], observed=True)
                .size().unstack("document_type", fill_value=0).reset_index())
    for c in ("post", "comment"):
        if c not in counts:
            counts[c] = 0
    ym = (df.groupby(["subreddit", "time_index"], observed=True)["year_month"]
            .first().reset_index())
    cross = counts.merge(ym, on=["subreddit", "time_index"])
    cross = cross.rename(columns={"post": "n_post", "comment": "n_comment"})
    cross["comment_post_ratio"] = cross["n_comment"] / cross["n_post"].replace(0, np.nan)

    out_dir.mkdir(parents=True, exist_ok=True)
    agg = agg.sort_values(["document_type", "subreddit", "time_index"]).reset_index(drop=True)
    cross = cross.sort_values(["subreddit", "time_index"]).reset_index(drop=True)
    for name, frame in (("series_by_doctype", agg), ("series_cross", cross)):
        frame.to_csv(out_dir / f"{name}.csv", index=False)
        C.write_parquet_atomic(__import__("pyarrow").Table.from_pandas(frame, preserve_index=False),
                               out_dir / f"{name}.parquet")

    n_low = int(agg["low_cell_flag"].sum())
    diag = {
        "scope_subreddits": CLIMATE_SUBREDDITS,
        "h3_frames": H3_FRAMES,
        "security_dropped": True,
        "break_time_index": BREAK_TIME_INDEX,
        "feb_2022_bin_absent": int(5 not in set(agg["time_index"])),
        "n_cells_by_doctype": {dtv: int((agg["document_type"] == dtv).sum())
                               for dtv in agg["document_type"].unique()},
        "low_cells_below_%d" % MIN_CELL_WARN: n_low,
        "time_index_observed": sorted(int(x) for x in agg["time_index"].unique()),
    }
    log.info("series_built", n_cells=len(agg), n_cross=len(cross), low_cells=n_low,
             break_at=BREAK_TIME_INDEX)
    return agg, cross, diag


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Build H1/H3 monthly ITS outcome series")
    ap.add_argument("--output-dir", default="data/processed/series")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    run_id = C.gen_run_id()
    started = C.utc_now_iso()
    log = C.JsonLogger("data/logs/series_build.log", run_id, task="build_series")
    out_dir = C.resolve(args.output_dir)
    if (out_dir / "series_by_doctype.parquet").exists() and not args.force:
        raise FileExistsError(f"{out_dir}/series_by_doctype.parquet exists; pass --force.")

    agg, cross, diag = build(out_dir, log)
    C.write_json_atomic({"run_id": run_id, **diag}, out_dir / "series_diagnostic.json")
    finished = C.utc_now_iso()
    C.write_manifest("series_build", run_id, "config/stm.yaml", started, finished,
                     input_counts={"frame_scores": "data/processed/frames/frame_scores.parquet"},
                     output_counts={"cells_by_doctype": len(agg), "cells_cross": len(cross)},
                     parameter_dump={"subreddits": CLIMATE_SUBREDDITS, "h3_frames": H3_FRAMES,
                                     "break_time_index": BREAK_TIME_INDEX},
                     extra={"diagnostic": diag})
    print(f"series written -> {out_dir} (by_doctype={len(agg)} cells, cross={len(cross)} cells); "
          f"low cells (<{MIN_CELL_WARN}): {diag['low_cells_below_%d' % MIN_CELL_WARN]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
