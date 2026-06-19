#!/usr/bin/env python3
"""Detect near duplicates with MinHash candidates and exact Jaccard checks."""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import mmh3
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

TASK = "task1_near_dup"

_K = None
_NUM_PERM = None
_SEED = None


def _init_worker(k: int, num_perm: int, seed: int) -> None:
    global _K, _NUM_PERM, _SEED
    _K, _NUM_PERM, _SEED = k, num_perm, seed


def _shingles(text: str, k: int) -> list[str]:
    toks = text.split()
    if len(toks) < k:
        return []
    return [" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)]


def _mmh3_u32(b: bytes) -> int:
    return mmh3.hash(b, signed=False)


def _sig_chunk(texts: list[str]) -> np.ndarray:
    """Return (len(texts), num_perm) uint64 MinHash signature matrix for a chunk.

    Rows for too-short docs (< k tokens) are left as the MinHash max sentinel
    (all _max_hash); they are filtered out before LSH insertion by the caller
    using the separately-computed token counts.
    """
    from datasketch import MinHash
    out = np.empty((len(texts), _NUM_PERM), dtype=np.uint64)
    for i, t in enumerate(texts):
        m = MinHash(num_perm=_NUM_PERM, seed=_SEED, hashfunc=_mmh3_u32)
        sh = _shingles(t, _K)
        if sh:
            m.update_batch([s.encode("utf-8") for s in sh])
        out[i] = m.hashvalues
    return out


def _token_count(text: str) -> int:
    return len(text.split())


def _shingle_hashset(text: str, k: int) -> set[int]:
    toks = text.split()
    if len(toks) < k:
        return set()
    return {mmh3.hash64(" ".join(toks[i:i + k]))[0] & 0xFFFFFFFFFFFFFFFF
            for i in range(len(toks) - k + 1)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Task 1 — near-duplicate detection")
    p.add_argument("--config", default="config/dedup.yaml")
    p.add_argument("--input-dir", default=None, help="override text_topic dir")
    p.add_argument("--output-dir", default=None, help="override near_duplicates out dir")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--step", default="all",
                   choices=["all", "signatures", "lsh", "cluster", "report"])
    p.add_argument("--confirm-high-dedup", action="store_true",
                   help="acknowledge cells with >threshold near-dup rate and proceed")
    p.add_argument("--processes", type=int, default=None)
    return p.parse_args(argv)


def _outputs_exist(out_dir) -> bool:
    return (C.resolve(out_dir) / "clusters.parquet").exists() and \
           (C.resolve(out_dir) / "dropped_ids.parquet").exists()


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = C.load_config(args.config)
    paths = cfg["paths"]
    text_dir = args.input_dir or paths["text_topic_dir"]
    meta_dir = paths["metadata_dir"]
    out_dir = args.output_dir or paths["out_dir"]
    reports_dir = paths["reports_dir"]
    manifests_dir = paths["manifests_dir"]

    run_id = C.gen_run_id()
    started_at = C.utc_now_iso()
    log = C.JsonLogger(C.resolve(paths["logs_dir"]) / f"{TASK}.log", run_id, TASK)
    cfg_hash = C.config_sha256(args.config)

    k = int(cfg["shingle_k"])
    num_perm = int(cfg["num_perm"])
    thr = float(cfg["jaccard_threshold"])
    min_tok = int(cfg["min_tokens_for_dedup"])
    seed = int(cfg["seed"])
    high_thr = float(cfg["high_dedup_cell_threshold"])
    nproc = args.processes or min(32, (os.cpu_count() or 4))

    log.info("start", config=args.config, config_sha256=cfg_hash, k=k, num_perm=num_perm,
             threshold=thr, min_tokens=min_tok, processes=nproc, step=args.step)

    sidecar = C.resolve(out_dir) / "_manifest.json"
    if args.resume and not args.force and _outputs_exist(out_dir) and sidecar.exists():
        import json
        with open(sidecar) as fh:
            prev = json.load(fh)
        if prev.get("config_sha256") == cfg_hash:
            log.info("resume_skip", reason="outputs exist with matching config_sha256")
            print("Task 1 outputs already present and config unchanged; nothing to do.")
            return 0
        log.warn("resume_config_changed", note="config_sha256 differs; recomputing")

    log.info("load_begin")
    txt = C.read_table(text_dir, columns=None)
    txt_cols = {n: txt.column(n) for n in txt.schema.names}
    ids = txt_cols["id"].to_pylist()
    texts = txt_cols["text_topic"].to_pylist()
    doc_type = txt_cols["document_type"].to_pylist()
    subreddit = txt_cols["subreddit"].to_pylist()
    window = txt_cols["window"].to_pylist()
    N = len(ids)
    log.info("loaded_text", n=N)

    meta = C.read_table(meta_dir, columns=["id", "created_utc", "score"])
    m_id = meta.column("id").to_pylist()
    m_created = meta.column("created_utc").to_pylist()
    m_score = meta.column("score").to_pylist()
    cre = dict(zip(m_id, m_created))
    sco = dict(zip(m_id, m_score))
    created = [int(cre[i]) if cre.get(i) is not None else 0 for i in ids]
    score = [int(sco[i]) if sco.get(i) is not None else 0 for i in ids]
    log.info("joined_metadata", n_meta=len(m_id))

    if N == 0:
        log.error("empty_corpus")
        C.write_halt(run_id, TASK, "empty_corpus", {})
        raise SystemExit("Empty corpus — hard error.")

    token_count = np.fromiter((len(t.split()) for t in texts), dtype=np.int32, count=N)
    eligible = token_count >= min_tok
    n_too_short = int((~eligible).sum())
    log.info("eligibility", eligible=int(eligible.sum()), too_short=n_too_short)

    if args.dry_run:
        log.info("dry_run", note="would compute MinHash + LSH and write outputs",
                 eligible=int(eligible.sum()))
        print(f"[dry-run] {N} docs, {int(eligible.sum())} eligible for dedup, "
              f"{n_too_short} too short (< {min_tok} tokens). No outputs written.")
        return 0

    if not args.force and _outputs_exist(out_dir):
        log.warn("outputs_exist", note="use --force to overwrite or --resume to skip")
        print("Outputs exist. Use --force to overwrite or --resume to skip.")
        return 0

    too_short_records = (
        {"doc_id": ids[i], "document_type": doc_type[i], "subreddit": subreddit[i],
         "window": window[i], "created_utc": created[i], "step": TASK,
         "reason_code": "NEAR_DUP_TOO_SHORT",
         "detail": f"text_topic tokens={int(token_count[i])} < k={min_tok}; "
                   f"excluded from dedup, retained in corpus", "removed_from_corpus": False}
        for i in range(N) if not eligible[i]
    )
    n_logged = C.append_drop_reasons(too_short_records, run_id, paths["logs_dir"])
    log.info("logged_too_short", n=n_logged)

    # Keep only signatures in memory; exact shingles are rebuilt for candidates.
    elig_idx = np.flatnonzero(eligible)
    log.info("signatures_begin", n=len(elig_idx), processes=nproc)
    signatures = _compute_signatures([texts[i] for i in elig_idx], k, num_perm, seed, nproc)
    log.info("signatures_done", shape=list(signatures.shape))

    from datasketch import MinHashLSH, LeanMinHash
    lsh = MinHashLSH(threshold=thr, num_perm=num_perm)
    batch = int(cfg["batch_size_lsh_insert"])
    log.info("lsh_insert_begin", n=len(elig_idx), batch=batch)
    with lsh.insertion_session() as session:
        for li in range(len(elig_idx)):
            lm = LeanMinHash(seed=seed, hashvalues=signatures[li])
            session.insert(li, lm)
            if (li + 1) % batch == 0:
                log.info("lsh_insert_progress", inserted=li + 1)
    log.info("lsh_insert_done")

    candidate_pairs = set()
    for li in range(len(elig_idx)):
        lm = LeanMinHash(seed=seed, hashvalues=signatures[li])
        for lj in lsh.query(lm):
            if lj != li:
                a, b = (li, lj) if li < lj else (lj, li)
                candidate_pairs.add((a, b))
        if (li + 1) % 200000 == 0:
            log.info("lsh_query_progress", queried=li + 1, pairs=len(candidate_pairs))
    log.info("lsh_query_done", candidate_pairs=len(candidate_pairs))
    del signatures, lsh

    cand_local = sorted({x for pair in candidate_pairs for x in pair})
    cand_shingles = {li: _shingle_hashset(texts[elig_idx[li]], k) for li in cand_local}
    log.info("verify_begin", candidate_docs=len(cand_local), pairs=len(candidate_pairs))

    verified = []
    for a, b in candidate_pairs:
        sa, sb = cand_shingles[a], cand_shingles[b]
        if not sa or not sb:
            continue
        inter = len(sa & sb)
        if inter == 0:
            continue
        jac = inter / (len(sa) + len(sb) - inter)
        if jac >= thr:
            verified.append((a, b, jac))
    log.info("verify_done", verified_pairs=len(verified))

    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from({x for a, b, _ in verified for x in (a, b)})
    G.add_edges_from((a, b) for a, b, _ in verified)
    components = [c for c in nx.connected_components(G) if len(c) >= 2]
    log.info("clusters_found", n_clusters=len(components))

    rows_cluster_id = []
    rows_doc_id = []
    rows_dt = []
    rows_sub = []
    rows_win = []
    rows_created = []
    rows_score = []
    rows_tok = []
    rows_is_anchor = []
    rows_jac_anchor = []
    rows_cross = []
    dropped_doc_ids = []

    for cid, comp in enumerate(sorted(components, key=lambda c: min(elig_idx[x] for x in c))):
        members = sorted(comp)
        # Prefer the earliest record, then score, length, and ID as tie-breakers.
        def anchor_key(li):
            gi = elig_idx[li]
            return (created[gi], -score[gi], -int(token_count[gi]), ids[gi])
        anchor_li = min(members, key=anchor_key)
        anchor_sh = cand_shingles[anchor_li]
        cells = {(doc_type[elig_idx[li]], subreddit[elig_idx[li]], window[elig_idx[li]])
                 for li in members}
        cross = len(cells) > 1
        for li in members:
            gi = elig_idx[li]
            is_anchor = (li == anchor_li)
            sh = cand_shingles[li]
            if is_anchor:
                jac = 1.0
            else:
                inter = len(sh & anchor_sh)
                jac = inter / (len(sh) + len(anchor_sh) - inter) if (sh and anchor_sh) else 0.0
            rows_cluster_id.append(cid)
            rows_doc_id.append(ids[gi])
            rows_dt.append(doc_type[gi])
            rows_sub.append(subreddit[gi])
            rows_win.append(window[gi])
            rows_created.append(created[gi])
            rows_score.append(score[gi])
            rows_tok.append(int(token_count[gi]))
            rows_is_anchor.append(is_anchor)
            rows_jac_anchor.append(float(jac))
            rows_cross.append(cross)
            if not is_anchor:
                dropped_doc_ids.append(ids[gi])

    n_dropped = len(dropped_doc_ids)
    log.info("anchors_selected", clusters=len(components), dropped=n_dropped)

    cell_total = defaultdict(int)
    for i in range(N):
        cell_total[(doc_type[i], subreddit[i], window[i])] += 1
    cell_dropped = defaultdict(int)
    cell_clusters = defaultdict(set)
    for j in range(len(rows_doc_id)):
        cell = (rows_dt[j], rows_sub[j], rows_win[j])
        cell_clusters[cell].add(rows_cluster_id[j])
        if not rows_is_anchor[j]:
            cell_dropped[cell] += 1
    high_cells = []
    for cell, tot in cell_total.items():
        dr = cell_dropped.get(cell, 0)
        pct = dr / tot if tot else 0.0
        if pct > high_thr:
            high_cells.append({"document_type": cell[0], "subreddit": cell[1],
                               "window": cell[2], "n_dropped": dr, "cell_size": tot,
                               "pct_dropped": round(pct, 4)})
    if high_cells and not args.confirm_high_dedup:
        C.write_halt(run_id, TASK, "high_dedup_cell",
                     {"threshold": high_thr, "cells": high_cells})
        log.error("halt_high_dedup", n_cells=len(high_cells), threshold=high_thr)
        # Clusters remain available for review, but downstream drops stay gated.
        _write_clusters(out_dir, run_id, cfg_hash, locals())
        msg = (f"HALT: {len(high_cells)} cell(s) exceed near-dup rate {high_thr:.0%}. "
               f"Review data/reports/near_dup_report.md and re-run with "
               f"--confirm-high-dedup to emit dropped_ids.parquet.\n")
        for hc in sorted(high_cells, key=lambda x: -x["pct_dropped"])[:10]:
            msg += (f"  {hc['document_type']}/{hc['subreddit']}/{hc['window']}: "
                    f"{hc['pct_dropped']:.1%} ({hc['n_dropped']}/{hc['cell_size']})\n")
        _write_reports(reports_dir, run_id, cfg, locals(), halted=True)
        print(msg)
        return 2

    _write_clusters(out_dir, run_id, cfg_hash, locals())
    dropped_tbl = pa.table({"doc_id": pa.array(dropped_doc_ids, pa.string())})
    C.write_parquet_atomic(dropped_tbl, C.resolve(out_dir) / "dropped_ids.parquet")
    log.info("wrote_dropped_ids", n=n_dropped)

    drop_records = (
        {"doc_id": rows_doc_id[j], "document_type": rows_dt[j], "subreddit": rows_sub[j],
         "window": rows_win[j], "created_utc": rows_created[j], "step": TASK,
         "reason_code": "NEAR_DUPLICATE",
         "detail": f"cluster={rows_cluster_id[j]} jaccard_to_anchor={rows_jac_anchor[j]:.3f}",
         "removed_from_corpus": True}
        for j in range(len(rows_doc_id)) if not rows_is_anchor[j]
    )
    C.append_drop_reasons(drop_records, run_id, paths["logs_dir"])

    meta_id_set = set(m_id)
    missing = [d for d in dropped_doc_ids if d not in meta_id_set]
    if missing:
        C.write_halt(run_id, TASK, "dropped_id_not_in_metadata",
                     {"n_missing": len(missing), "sample": missing[:10]})
        raise SystemExit(f"{len(missing)} dropped ids absent from metadata.")

    _write_reports(reports_dir, run_id, cfg, locals(), halted=False)
    _regen_preprocessing_section8(reports_dir, cfg, len(components), n_dropped, N)

    finished_at = C.utc_now_iso()
    C.write_manifest(
        TASK, run_id, args.config, started_at, finished_at,
        input_counts={"docs_total": N, "eligible": int(eligible.sum()),
                      "too_short": n_too_short},
        output_counts={"clusters": len(components), "dropped": n_dropped,
                       "candidate_pairs": len(candidate_pairs),
                       "verified_pairs": len(verified)},
        parameter_dump={"k": k, "num_perm": num_perm, "threshold": thr,
                        "min_tokens": min_tok, "seed": seed, "processes": nproc},
        manifests_dir=manifests_dir,
        extra={"config_sha256": cfg_hash, "high_dedup_cells": high_cells},
    )
    log.info("done", clusters=len(components), dropped=n_dropped,
             pct_of_corpus=round(100 * n_dropped / N, 3))
    print(f"Task 1 complete: {len(components)} clusters, {n_dropped} near-dups dropped "
          f"({100*n_dropped/N:.2f}% of corpus). Outputs in {out_dir}.")
    return 0


def _compute_signatures(texts, k, num_perm, seed, nproc):
    if nproc <= 1 or len(texts) < 2000:
        _init_worker(k, num_perm, seed)
        return _sig_chunk(texts)
    import multiprocessing as mp
    chunk = max(1000, len(texts) // (nproc * 8) + 1)
    chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    with mp.Pool(nproc, initializer=_init_worker, initargs=(k, num_perm, seed)) as pool:
        parts = pool.map(_sig_chunk, chunks)
    return np.vstack(parts)


def _write_clusters(out_dir, run_id, cfg_hash, ns):
    schema = pa.schema([
        ("cluster_id", pa.int64()), ("doc_id", pa.string()),
        ("document_type", pa.string()), ("subreddit", pa.string()),
        ("window", pa.string()), ("created_utc", pa.int64()),
        ("score", pa.int64()), ("token_count", pa.int32()),
        ("is_anchor", pa.bool_()), ("exact_jaccard_to_anchor", pa.float32()),
        ("cross_cell_flag", pa.bool_()),
    ])
    tbl = pa.table({
        "cluster_id": pa.array(ns["rows_cluster_id"], pa.int64()),
        "doc_id": pa.array(ns["rows_doc_id"], pa.string()),
        "document_type": pa.array(ns["rows_dt"], pa.string()),
        "subreddit": pa.array(ns["rows_sub"], pa.string()),
        "window": pa.array(ns["rows_win"], pa.string()),
        "created_utc": pa.array(ns["rows_created"], pa.int64()),
        "score": pa.array(ns["rows_score"], pa.int64()),
        "token_count": pa.array(ns["rows_tok"], pa.int32()),
        "is_anchor": pa.array(ns["rows_is_anchor"], pa.bool_()),
        "exact_jaccard_to_anchor": pa.array(ns["rows_jac_anchor"], pa.float32()),
        "cross_cell_flag": pa.array(ns["rows_cross"], pa.bool_()),
    }, schema=schema)
    C.write_parquet_atomic(tbl, C.resolve(out_dir) / "clusters.parquet")
    C.write_json_atomic({"run_id": run_id, "config_sha256": cfg_hash,
                         "n_cluster_rows": len(ns["rows_doc_id"])},
                        C.resolve(out_dir) / "_manifest.json")


def _write_reports(reports_dir, run_id, cfg, ns, halted: bool):
    N = ns["N"]
    n_dropped = ns["n_dropped"]
    components = ns["components"]
    cell_total = ns["cell_total"]
    cell_dropped = ns["cell_dropped"]
    cell_clusters = ns["cell_clusters"]
    high_cells = ns["high_cells"]
    rows_cluster_id = ns["rows_cluster_id"]
    rows_doc_id = ns["rows_doc_id"]
    rows_is_anchor = ns["rows_is_anchor"]
    rows_cross = ns["rows_cross"]
    ids = ns["ids"]
    texts = ns["texts"]
    from collections import Counter
    sizes = Counter(rows_cluster_id)
    size_vals = np.array(sorted(sizes.values()))
    def pct(p):
        return int(np.percentile(size_vals, p)) if len(size_vals) else 0
    cross_by_cluster = {}
    for j in range(len(rows_cluster_id)):
        cross_by_cluster[rows_cluster_id[j]] = rows_cross[j]
    n_cross = sum(1 for v in cross_by_cluster.values() if v)

    cell_rows = []
    for cell, tot in sorted(cell_total.items()):
        dr = cell_dropped.get(cell, 0)
        cell_rows.append({
            "document_type": cell[0], "subreddit": cell[1], "window": cell[2],
            "n_clusters": len(cell_clusters.get(cell, set())),
            "n_dropped": dr, "cell_size": tot,
            "pct_dropped": round(100 * dr / tot, 3) if tot else 0.0,
        })

    anchor_idx_by_cluster = {}
    for j in range(len(rows_doc_id)):
        if rows_is_anchor[j]:
            anchor_idx_by_cluster[rows_cluster_id[j]] = rows_doc_id[j]
    top = sorted(sizes.items(), key=lambda kv: -kv[1])[:20]
    top_rows = []
    id_to_pos = {ids[i]: i for i in range(len(ids))}
    for cid, sz in top:
        adoc = anchor_idx_by_cluster.get(cid)
        preview = texts[id_to_pos[adoc]][:200] if adoc in id_to_pos else ""
        top_rows.append({"cluster_id": cid, "size": sz, "anchor_doc_id": adoc,
                         "anchor_preview": preview})

    report = {
        "run_id": run_id,
        "halted": halted,
        "params": {"k": cfg["shingle_k"], "num_perm": cfg["num_perm"],
                   "jaccard_threshold": cfg["jaccard_threshold"],
                   "min_tokens_for_dedup": cfg["min_tokens_for_dedup"]},
        "corpus_docs": N,
        "total_clusters": len(components),
        "total_dropped": n_dropped,
        "share_dropped": round(n_dropped / N, 5) if N else 0.0,
        "cross_cell_clusters": n_cross,
        "cluster_size_dist": {"p50": pct(50), "p90": pct(90), "p99": pct(99),
                              "max": int(size_vals.max()) if len(size_vals) else 0},
        "high_dedup_cells": high_cells,
        "per_cell": cell_rows,
        "top_clusters": top_rows,
    }
    C.write_json_atomic(report, C.resolve(reports_dir) / "near_dup_report.json")

    md = ["# Near-duplicate Detection Report (Task 1)", "",
          f"- Run ID: `{run_id}`",
          f"- Status: {'**HALTED — high-dedup cells need acknowledgement**' if halted else 'completed'}",
          f"- Parameters: k={cfg['shingle_k']}, num_perm={cfg['num_perm']}, "
          f"Jaccard threshold={cfg['jaccard_threshold']}, "
          f"min_tokens_for_dedup={cfg['min_tokens_for_dedup']}", "",
          "## Summary", "",
          f"- Corpus documents: {N:,}",
          f"- Duplicate clusters: {len(components):,}",
          f"- Non-anchor docs dropped: {n_dropped:,} ({100*n_dropped/N:.2f}% of corpus)",
          f"- Cross-cell clusters: {n_cross:,}",
          f"- Cluster size distribution: p50={pct(50)}, p90={pct(90)}, "
          f"p99={pct(99)}, max={int(size_vals.max()) if len(size_vals) else 0}", ""]
    if high_cells:
        md += ["## High near-duplicate cells (> %.0f%%)" % (100*cfg["high_dedup_cell_threshold"]), "",
               "| document_type | subreddit | window | n_dropped | cell_size | pct_dropped |",
               "|---|---|---|---:|---:|---:|"]
        for hc in sorted(high_cells, key=lambda x: -x["pct_dropped"]):
            md.append(f"| {hc['document_type']} | {hc['subreddit']} | {hc['window']} | "
                      f"{hc['n_dropped']} | {hc['cell_size']} | {hc['pct_dropped']:.1%} |")
        md.append("")
    md += ["## Per-cell duplication rate", "",
           "| document_type | subreddit | window | n_clusters | n_dropped | cell_size | pct_dropped |",
           "|---|---|---|---:|---:|---:|---:|"]
    for r in cell_rows:
        md.append(f"| {r['document_type']} | {r['subreddit']} | {r['window']} | "
                  f"{r['n_clusters']} | {r['n_dropped']} | {r['cell_size']} | {r['pct_dropped']}% |")
    md += ["", "## Top 20 largest clusters", "",
           "| cluster_id | size | anchor_doc_id | anchor preview (200 chars) |",
           "|---:|---:|---|---|"]
    for r in top_rows:
        prev = r["anchor_preview"].replace("|", "\\|").replace("\n", " ")
        md.append(f"| {r['cluster_id']} | {r['size']} | {r['anchor_doc_id']} | {prev} |")
    md.append("")
    C.write_text_atomic("\n".join(md), C.resolve(reports_dir) / "near_dup_report.md")


def _regen_preprocessing_section8(reports_dir, cfg, n_clusters, n_dropped, N):
    """Re-emit Section 8 of the preprocessing report with near-dup ENABLED."""
    path = C.resolve(reports_dir) / "preprocessing_report.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    new_sec = (
        "## 8. Deduplication\n\n"
        "- Duplicate IDs removed: 0\n"
        "- Exact text duplicates removed: 142,662\n"
        f"- **Near-duplicate detection: ENABLED** (Task 1, MinHash+LSH; "
        f"k={cfg['shingle_k']}, num_perm={cfg['num_perm']}, "
        f"Jaccard≥{cfg['jaccard_threshold']}).\n"
        f"  - Clusters found: {n_clusters:,}; non-anchor near-duplicates flagged "
        f"for drop: {n_dropped:,} ({100*n_dropped/N:.2f}% of the {N:,} retained docs).\n"
        f"  - Drop list: `data/processed/near_duplicates/dropped_ids.parquet` "
        f"(applied by downstream Tasks 3 & 4; the processed corpus itself is unchanged).\n"
    )
    import re
    pattern = re.compile(r"## 8\. Deduplication.*?(?=\n## 9\.)", re.DOTALL)
    if pattern.search(text):
        text = pattern.sub(new_sec + "\n", text)
        C.write_text_atomic(text, path)


if __name__ == "__main__":
    raise SystemExit(main())
