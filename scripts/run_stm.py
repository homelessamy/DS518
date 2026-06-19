#!/usr/bin/env python3
"""Prepare data, select K, and run the structural topic models."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

TASK = "task3_stm"
DT_MAP = {"posts": "post", "comments": "comment"}
RSCRIPT = os.environ.get("RSCRIPT_BIN",
                         "/lustre/home/mahmed/miniconda3/envs/myenv/bin/Rscript")


def stratified_sample(dt_value, dropped, cfg, seed, log):
    """3a — stratified subreddit x window sample for K-selection."""
    s = cfg["sampling"]
    target = int(s["target_per_document_type"])
    lo, hi = int(s["min_per_cell"]), int(s["max_per_cell"])
    meta = C.read_table("data/processed/metadata",
                        columns=["id", "document_type", "subreddit", "window"])
    ids = meta.column("id").to_pylist()
    dt = meta.column("document_type").to_pylist()
    sub = meta.column("subreddit").to_pylist()
    win = meta.column("window").to_pylist()
    cells = {}
    for i in range(len(ids)):
        if dt[i] != dt_value or ids[i] in dropped:
            continue
        cells.setdefault((sub[i], win[i]), []).append(ids[i])
    total = sum(len(v) for v in cells.values())
    if total <= target:
        chosen = [x for v in cells.values() for x in v]
        log.info("sample_all", document_type=dt_value, n=len(chosen))
        return set(chosen), total
    alloc = {}
    for c, v in cells.items():
        raw = target * len(v) / total
        alloc[c] = int(min(max(lo, round(raw)), hi, len(v)))
    rng = np.random.default_rng(seed)
    chosen = []
    for c in sorted(cells):
        pool = sorted(cells[c])
        k = min(alloc[c], len(pool))
        pick = rng.choice(len(pool), size=k, replace=False)
        chosen.extend(pool[j] for j in pick)
    log.info("sampled", document_type=dt_value, n=len(chosen), cells=len(cells))
    return set(chosen), total


def materialize_csv(dt_value, id_set, out_csv, log):
    """Join text_topic + metadata for the given ids, write CSV for R."""
    tt = C.load_dataset("data/processed/text_topic")
    meta = C.read_table("data/processed/metadata",
                        columns=["id", "subreddit", "window", "time_index",
                                 "document_type", "created_utc"])
    meta_t = meta.filter(pc.field("document_type") == dt_value)
    m = {r["id"]: r for r in meta_t.to_pylist()}
    text_t = tt.to_table(columns=["id", "text_topic"],
                         filter=pc.field("document_type") == dt_value)
    txt = dict(zip(text_t.column("id").to_pylist(), text_t.column("text_topic").to_pylist()))
    n = 0
    tmp = str(out_csv) + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "text_topic", "subreddit", "window", "time_index",
                    "document_type", "created_utc"])
        for doc_id in sorted(id_set):
            mm = m.get(doc_id)
            if mm is None:
                continue
            w.writerow([doc_id, txt.get(doc_id, ""), mm["subreddit"], mm["window"],
                        mm["time_index"], mm["document_type"], mm["created_utc"]])
            n += 1
    os.replace(tmp, out_csv)
    log.info("materialized_csv", path=str(out_csv), rows=n)
    return n


def run_r(stage, doctype, indir, outdir, cfg, log, K=0):
    """Run the R stage and stream timestamped output to its progress log."""
    import shutil
    import time
    p = cfg["prep"]
    ks = cfg["ksearch"]
    ft = cfg["fit"]
    cmd = [RSCRIPT, str(C.resolve(cfg["paths"]["rscript"])),
           "--stage", stage, "--doctype", doctype,
           "--indir", str(indir), "--outdir", str(outdir),
           "--seed", str(cfg["seed"]), "--threads", str(cfg["threads"]),
           "--lower-thresh", str(p["lower_thresh"]),
           "--halt-doc-loss-pct", str(p["halt_doc_loss_pct"]),
           "--kgrid", ",".join(str(k) for k in ks["K_values"]),
           "--max-em-its-search", str(ks["max_em_its"]),
           "--max-em-its-fit", str(ft["max_em_its"]),
           "--emtol", str(ft["emtol"]),
           "--checkpoint-every", str(ft.get("checkpoint_every", 5))]
    if K:
        cmd += ["--K", str(K)]
    full_cmd = (["stdbuf", "-oL", "-eL"] if shutil.which("stdbuf") else []) + cmd
    prog_path = C.resolve(cfg["paths"]["logs_dir"]) / f"task3_stm_{doctype}_{stage}_progress.log"
    prog_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("invoke_R", stage=stage, threads=cfg["threads"], progress_log=str(prog_path),
             cmd=" ".join(cmd))
    env = dict(os.environ, OMP_NUM_THREADS=str(cfg["threads"]),
               OPENBLAS_NUM_THREADS=str(cfg["threads"]),
               MKL_NUM_THREADS=str(cfg["threads"]))
    captured = []
    t0 = time.time()
    with open(prog_path, "a", encoding="utf-8") as pf:
        pf.write(f"\n===== {C.utc_now_iso()} START {stage} {doctype} threads={cfg['threads']} "
                 f"K={K or '-'} =====\n")
        pf.flush()
        proc = subprocess.Popen(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env=env)
        for line in proc.stdout:
            line = line.rstrip("\n")
            if not line:
                continue
            rec = f"{C.utc_now_iso()} (+{time.time()-t0:8.1f}s) {line}"
            pf.write(rec + "\n")
            pf.flush()
            sys.stderr.write(rec + "\n")
            sys.stderr.flush()
            captured.append(line)
        proc.wait()
        el = round(time.time() - t0, 1)
        pf.write(f"===== {C.utc_now_iso()} END {stage} {doctype} exit={proc.returncode} "
                 f"elapsed={el}s =====\n")
        pf.flush()
    log.info("R_exit", stage=stage, code=proc.returncode, elapsed_s=el)
    text = "\n".join(captured)
    return proc.returncode, text


def csv_to_parquet_topic_proportions(csv_path, out_path, K, log):
    rows = list(csv.DictReader(open(csv_path)))
    topic_cols = [f"topic_{i+1}" for i in range(K)]
    data = {
        "doc_id": [r["doc_id"] for r in rows],
        "document_type": [r["document_type"] for r in rows],
        "subreddit": [r["subreddit"] for r in rows],
        "window": [r["window"] for r in rows],
        "created_utc": pa.array([int(float(r["created_utc"])) for r in rows], pa.int64()),
        "time_index": pa.array([int(float(r["time_index"])) for r in rows], pa.int8()),
    }
    fields = [("doc_id", pa.string()), ("document_type", pa.string()),
              ("subreddit", pa.string()), ("window", pa.string()),
              ("created_utc", pa.int64()), ("time_index", pa.int8())]
    mat = np.array([[float(r[tc]) for tc in topic_cols] for r in rows], dtype=np.float64)
    if len(rows):
        rs = mat.sum(axis=1)
        if not np.allclose(rs, 1.0, atol=1e-6):
            bad = int(np.argmax(np.abs(rs - 1.0)))
            raise ValueError(f"topic proportions row {bad} sums to {rs[bad]} (!=1±1e-6)")
    for j, tc in enumerate(topic_cols):
        data[tc] = pa.array(mat[:, j].astype(np.float32), pa.float32())
        fields.append((tc, pa.float32()))
    tbl = pa.table(data, schema=pa.schema(fields))
    C.write_parquet_atomic(tbl, out_path)
    log.info("wrote_topic_proportions", rows=tbl.num_rows, path=str(out_path))
    return tbl.num_rows


def csv_to_parquet_beta(csv_path, out_path, log):
    rows = list(csv.DictReader(open(csv_path)))
    tbl = pa.table({
        "topic_id": pa.array([int(r["topic_id"]) for r in rows], pa.int32()),
        "term": pa.array([r["term"] for r in rows], pa.string()),
        "log_prob": pa.array([float(r["log_prob"]) for r in rows], pa.float64()),
    }, schema=pa.schema([("topic_id", pa.int32()), ("term", pa.string()),
                         ("log_prob", pa.float64())]))
    C.write_parquet_atomic(tbl, out_path)
    log.info("wrote_beta_matrix", rows=tbl.num_rows, path=str(out_path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Task 3 — STM driver")
    ap.add_argument("--config", default="config/stm.yaml")
    ap.add_argument("--document-type", required=True, choices=["posts", "comments"])
    ap.add_argument("--stage", default="all", choices=["prep", "ksearch", "fit", "all"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-ksearch", action="store_true",
                    help="acknowledge Gate G2 and allow the full fit")
    ap.add_argument("--K", type=int, default=0, help="override chosen K for fit")
    args = ap.parse_args(argv)

    cfg = C.load_config(args.config)
    dt_value = DT_MAP[args.document_type]
    run_id = C.gen_run_id()
    started_at = C.utc_now_iso()
    log = C.JsonLogger("data/logs/%s_%s.log" % (TASK, args.document_type), run_id, TASK)
    models_dir = C.resolve(cfg["paths"]["models_dir"]) / args.document_type
    models_dir.mkdir(parents=True, exist_ok=True)
    dropped = set(pq.read_table(C.resolve(cfg["paths"]["dropped_ids"])).column("doc_id").to_pylist())
    log.info("start", document_type=args.document_type, stage=args.stage, n_dropped=len(dropped))

    if args.dry_run:
        ssample, total = stratified_sample(dt_value, dropped, cfg, cfg["seed"], log)
        print(f"[dry-run] {args.document_type}: corpus(minus drops)={total}, "
              f"k-selection sample={len(ssample)}. No outputs written.")
        return 0

    if args.stage in ("prep", "ksearch", "all"):
        ssample, total = stratified_sample(dt_value, dropped, cfg, cfg["seed"], log)
        C.write_parquet_atomic(
            pa.table({"doc_id": pa.array(sorted(ssample), pa.string())}),
            models_dir / "k_selection_sample_ids.parquet")
        materialize_csv(dt_value, ssample, models_dir / "corpus.csv", log)
        rc, output = run_r("prep", args.document_type, models_dir, models_dir, cfg, log)
        if rc == 3:
            diag = json.loads((models_dir / "prep_diagnostics.json").read_text())
            C.write_halt(run_id, TASK, "prepDocuments_doc_loss",
                         diag, gate_id="prep",
                         summary=(f"HALT: prepDocuments removed {diag['pct_docs_removed']}% of "
                                  f"{args.document_type} docs (> {diag['halt_doc_loss_pct']}% "
                                  f"threshold). Indicates an upstream topic-track problem. "
                                  f"No K-selection run."))
            print(f"HALT: prepDocuments removed {diag['pct_docs_removed']}% (> "
                  f"{diag['halt_doc_loss_pct']}%).")
            return 3
        if rc != 0:
            C.write_halt(run_id, TASK, "R_prep_failed", {"code": rc},
                         summary=f"HALT: R prep stage failed (exit {rc}). See logs.",
                         traceback=output[-4000:])
            return rc

    if args.stage in ("ksearch", "all"):
        rc, output = run_r("ksearch", args.document_type, models_dir, models_dir, cfg, log)
        if rc != 0:
            C.write_halt(run_id, TASK, "R_ksearch_failed", {"code": rc},
                         summary=f"HALT: R ksearch failed (exit {rc}).",
                         traceback=output[-4000:])
            return rc
        pf = json.loads((models_dir / "pareto_frontier.json").read_text())
        chosen = pf["chosen_K"]
        summary = (
            f"G2 review required before the {args.document_type} full fit. "
            f"The {len(ssample):,}-document search selected K={chosen}; Pareto set: "
            f"{pf['pareto_optimal_K']}. {pf['rationale']} Review the K-selection plot "
            f"and FREX terms in {models_dir}, then run the fit stage."
        )
        C.write_halt(run_id, TASK, "ksearch_done_gate_G2",
                     {"document_type": args.document_type, "chosen_K": chosen,
                      "pareto_optimal_K": pf["pareto_optimal_K"]},
                     gate_id="G2", awaiting_human_ack=True, summary=summary)
        log.info("gate_G2", document_type=args.document_type, chosen_K=chosen)
        print(f"G2 ({args.document_type}): chosen K={chosen} "
              f"(Pareto {pf['pareto_optimal_K']}). Review diagnostics, then run --stage fit "
              f"--K {chosen}.")
        if args.stage == "all" and not args.confirm_ksearch:
            return 0

    if args.stage == "fit" or (args.stage == "all" and args.confirm_ksearch):
        if args.K:
            chosen = args.K
        else:
            pf = json.loads((models_dir / "pareto_frontier.json").read_text())
            chosen = pf["chosen_K"]
        full_ids = set()
        meta = C.read_table("data/processed/metadata", columns=["id", "document_type"])
        for i, d in zip(meta.column("id").to_pylist(), meta.column("document_type").to_pylist()):
            if d == dt_value and i not in dropped:
                full_ids.add(i)
        materialize_csv(dt_value, full_ids, models_dir / "corpus.csv", log)
        rc, output = run_r("prep", args.document_type, models_dir, models_dir, cfg, log)
        if rc != 0:
            C.write_halt(run_id, TASK, "R_fullprep_failed", {"code": rc},
                         summary=f"HALT: R full-corpus prep failed (exit {rc}).",
                         traceback=output[-4000:])
            return rc
        rc, output = run_r("fit", args.document_type, models_dir, models_dir, cfg, log, K=chosen)
        if rc != 0:
            C.write_halt(run_id, TASK, "R_fit_failed", {"code": rc},
                         summary=f"HALT: R full fit failed (exit {rc}).",
                         traceback=output[-4000:])
            return rc
        n_tp = csv_to_parquet_topic_proportions(
            models_dir / "topic_proportions.csv",
            models_dir / "topic_proportions.parquet", chosen, log)
        csv_to_parquet_beta(models_dir / "beta_matrix.csv",
                            models_dir / "beta_matrix.parquet", log)
        conv = json.loads((models_dir / "fit_convergence.json").read_text())
        finished_at = C.utc_now_iso()
        C.write_manifest(TASK + "_" + args.document_type, run_id, args.config,
                         started_at, finished_at,
                         input_counts={"full_corpus": len(full_ids)},
                         output_counts={"topic_proportions": n_tp, "K": chosen},
                         parameter_dump={"chosen_K": chosen, "max_em_its": cfg["fit"]["max_em_its"],
                                         "emtol": cfg["fit"]["emtol"], "threads": cfg["threads"]},
                         extra={"convergence": conv})
        print(f"Task 3 full fit complete ({args.document_type}, K={chosen}): "
              f"{n_tp:,} topic_proportions rows. converged={conv['converged']} "
              f"hit_max_its={conv['hit_max_its']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
