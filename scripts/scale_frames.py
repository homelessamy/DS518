#!/usr/bin/env python3
"""Map STM topic proportions to document-level frame scores."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402
import DS518.scripts.pilot_coding_lib as L  # noqa: E402
import DS518.scripts.topic_labels as T  # noqa: E402

K_BY_DT = {"posts": 70, "comments": 30}
SIX_FRAMES = list(L.SUBSTANTIVE_FRAMES)
FRAME_BUCKETS = SIX_FRAMES + ["no_frame"]
THETA_SUM_TOL = 1e-3


def load_topic_frame_map(document_type: str) -> dict[int, dict]:
    """Read the validated topic-to-frame map for one document type."""
    sheet = C.resolve(f"data/coding/topics/topic_label_sheet_{document_type}.xlsx")
    rows = T.load_labels(sheet)
    K = K_BY_DT[document_type]
    if len(rows) != K:
        raise ValueError(f"{document_type}: expected {K} topic rows, got {len(rows)}")
    out: dict[int, dict] = {}
    for r in rows:
        t = r["topic"]
        if r["climate_relevant"] == "yes":
            fr = r["frame"]
            if fr is None:
                raise ValueError(f"{document_type} topic {t}: climate-relevant but frame unset")
            bucket = "no_frame" if fr == "NO_FRAME" else fr
            out[t] = {"climate_relevant": True, "bucket": bucket}
        else:
            out[t] = {"climate_relevant": False, "bucket": "off_topic"}
    missing = sorted(set(range(1, K + 1)) - set(out))
    if missing:
        raise ValueError(f"{document_type}: topics missing from sheet: {missing}")
    return out


def scale_document_type(document_type: str, log: C.JsonLogger):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    K = K_BY_DT[document_type]
    tmap = load_topic_frame_map(document_type)

    prop_path = C.resolve(f"data/models/stm/{document_type}/topic_proportions.parquet")
    key_cols = ["doc_id", "document_type", "subreddit", "window", "created_utc", "time_index"]
    topic_cols = [f"topic_{k}" for k in range(1, K + 1)]
    tbl = pq.read_table(prop_path, columns=key_cols + topic_cols)
    n = tbl.num_rows

    theta = np.column_stack([tbl.column(c).to_numpy(zero_copy_only=False)
                             for c in topic_cols]).astype("float64")
    row_sums = theta.sum(axis=1)
    max_dev = float(np.abs(row_sums - 1.0).max())
    if max_dev > THETA_SUM_TOL:
        raise ValueError(f"{document_type}: theta rows deviate from 1 by up to {max_dev:.2e} "
                         f"(> tol {THETA_SUM_TOL}); refusing to scale un-normalised proportions")

    climate_idx = np.array([t - 1 for t in range(1, K + 1) if tmap[t]["climate_relevant"]], dtype=int)
    bucket_idx = {b: np.array([t - 1 for t in range(1, K + 1) if tmap[t]["bucket"] == b], dtype=int)
                  for b in FRAME_BUCKETS}

    climate_relevance = theta[:, climate_idx].sum(axis=1) if climate_idx.size else np.zeros(n)
    non_climate_mass = 1.0 - climate_relevance
    frame_mass = {b: (theta[:, bucket_idx[b]].sum(axis=1) if bucket_idx[b].size else np.zeros(n))
                  for b in FRAME_BUCKETS}

    dominant_topic = theta.argmax(axis=1) + 1
    dom_is_climate = np.array([tmap[int(t)]["climate_relevant"] for t in dominant_topic])
    dom_frame = np.array(
        [tmap[int(t)]["bucket"] if tmap[int(t)]["climate_relevant"] else "off_topic"
         for t in dominant_topic], dtype=object)

    recon = non_climate_mass + sum(frame_mass.values())
    recon_dev = float(np.abs(recon - 1.0).max())
    if recon_dev > 1e-6:
        raise ValueError(f"{document_type}: frame buckets + non-climate deviate from 1 by "
                         f"{recon_dev:.2e}; topic->bucket partition is not exhaustive/disjoint")
    cr_dev = float(np.abs(climate_relevance - sum(frame_mass.values())).max())
    if cr_dev > 1e-6:
        raise ValueError(f"{document_type}: climate_relevance != sum of frame buckets "
                         f"(max dev {cr_dev:.2e})")

    cols = {c: tbl.column(c) for c in key_cols}
    cols["climate_relevance"] = pa.array(climate_relevance, type=pa.float64())
    cols["non_climate_mass"] = pa.array(non_climate_mass, type=pa.float64())
    for b in FRAME_BUCKETS:
        cols[f"frame_{b}"] = pa.array(frame_mass[b], type=pa.float64())
    cols["dominant_topic"] = pa.array(dominant_topic.astype("int32"), type=pa.int32())
    cols["dominant_is_climate"] = pa.array(dom_is_climate, type=pa.bool_())
    cols["dominant_frame"] = pa.array(dom_frame.astype(str), type=pa.string())
    out_tbl = pa.table(cols)

    diag = {
        "document_type": document_type,
        "n_documents": int(n),
        "K": K,
        "theta_row_sum_max_dev": max_dev,
        "n_climate_relevant_topics": int(climate_idx.size),
        "climate_relevant_topics": [int(t) for t in range(1, K + 1) if tmap[t]["climate_relevant"]],
        "frame_topic_counts": {b: int(bucket_idx[b].size) for b in FRAME_BUCKETS},
        "mean_climate_relevance": float(climate_relevance.mean()),
        "mean_frame_mass": {b: float(frame_mass[b].mean()) for b in FRAME_BUCKETS},
        "mean_frame_share_within_climate": {
            b: (float(frame_mass[b].sum() / climate_relevance.sum())
                if climate_relevance.sum() > 0 else 0.0) for b in SIX_FRAMES},
        "dominant_frame_doc_counts": {
            str(k): int(v) for k, v in zip(*np.unique(dom_frame.astype(str), return_counts=True))},
        "security_structurally_empty": bool(bucket_idx["security"].size == 0),
    }
    log.info("scaled", document_type=document_type, n=n,
             climate_topics=int(climate_idx.size),
             mean_climate_relevance=round(diag["mean_climate_relevance"], 4),
             security_empty=diag["security_structurally_empty"])
    return out_tbl, diag


def _main(argv=None) -> int:
    import argparse
    import pyarrow as pa

    ap = argparse.ArgumentParser(description="Scale validated frame axis to corpus via STM topics")
    ap.add_argument("--document-type", choices=["posts", "comments", "both"], default="both")
    ap.add_argument("--output-dir", default="data/processed/frames")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    run_id = C.gen_run_id()
    started = C.utc_now_iso()
    log = C.JsonLogger("data/logs/frame_scaling.log", run_id, task="scale_frames")
    out_dir = C.resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "frame_scores.parquet"
    if out_path.exists() and not args.force:
        raise FileExistsError(f"{out_path} exists; pass --force to overwrite.")

    dts = ["posts", "comments"] if args.document_type == "both" else [args.document_type]
    tables, diags, input_counts, output_counts = [], [], {}, {}
    for dt in dts:
        tbl, diag = scale_document_type(dt, log)
        tables.append(tbl)
        diags.append(diag)
        input_counts[dt] = diag["n_documents"]
        output_counts[dt] = tbl.num_rows

    combined = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    ids = combined.column("doc_id").to_pylist()
    if len(ids) != len(set(ids)):
        raise ValueError("doc_id not unique across written frame_scores")
    C.write_parquet_atomic(combined, out_path)

    diag_payload = {"run_id": run_id, "document_types": diags,
                    "frame_vocabulary": SIX_FRAMES, "buckets": FRAME_BUCKETS,
                    "note": ("frame_<f> columns are RAW theta mass; conditional frame "
                             "share = frame_<f> / climate_relevance is a series-construction "
                             "choice. security has no topic and is structurally 0.")}
    C.write_json_atomic(diag_payload, out_dir / "frame_scaling_diagnostic.json")

    finished = C.utc_now_iso()
    C.write_manifest("frames_scale", run_id, "config/stm.yaml", started, finished,
                     input_counts, output_counts,
                     parameter_dump={"document_types": dts, "frames": SIX_FRAMES,
                                     "buckets": FRAME_BUCKETS},
                     extra={"diagnostic": diag_payload})
    log.info("done", out=str(out_path), total=combined.num_rows)
    print(f"frame_scores written: {out_path} ({combined.num_rows} docs); "
          f"diagnostic -> {out_dir / 'frame_scaling_diagnostic.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
