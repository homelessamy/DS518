#!/usr/bin/env python3
"""Build lexical dictionaries and score MFD and policy categories."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "preprocess"))
import DS518.scripts.common as C  # noqa: E402

TASK = "task4_lexical_scores"


def _lexical_normalizer(spacy_model: str):
    import text_utils as TU
    nlp = TU.get_nlp(spacy_model)
    eng = TU.english_stopwords(spacy_model)
    reddit = TU.load_reddit_stopwords(str(C.resolve("config/reddit_stopwords.txt")))

    def norm(term: str) -> list[str]:
        doc = nlp(term)
        return TU.normalize_lexical_from_doc(doc, eng_stopwords=eng,
                                             reddit_stopwords=reddit).split()
    return norm


def build_vocab(dropped: set, log) -> Counter:
    ds = C.load_dataset("data/processed/text_lexical")
    vocab = Counter()
    scanner = ds.scanner(columns=["id", "text_lexical"], batch_size=20000)
    n = 0
    for batch in scanner.to_batches():
        ids = batch.column("id").to_pylist()
        txt = batch.column("text_lexical").to_pylist()
        for i, t in zip(ids, txt):
            if i in dropped or not t:
                continue
            vocab.update(t.split())
            n += 1
    log.info("vocab_built", docs=n, vocab_size=len(vocab))
    return vocab


def fetch_mfd(url: str, raw_path, log) -> None:
    raw_path = C.resolve(raw_path)
    if raw_path.exists() and raw_path.stat().st_size > 0:
        log.info("mfd_present", path=str(raw_path))
        return
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    import requests
    log.info("mfd_download", url=url)
    r = requests.get(url, timeout=60, allow_redirects=True)
    if r.status_code != 200 or not r.content:
        raise FileNotFoundError(
            f"MFD 2.0 download failed (HTTP {r.status_code}). Drop the .dic file at "
            f"{raw_path} manually and re-run.")
    raw_path.write_bytes(r.content)
    log.info("mfd_downloaded", bytes=len(r.content))


def parse_dic(path) -> dict:
    """Parse a LIWC-format .dic into {categories:{name:{id,patterns}}, category_index}."""
    lines = C.resolve(path).read_text(encoding="utf-8", errors="replace").splitlines()
    pct = [i for i, ln in enumerate(lines) if ln.strip() == "%"]
    if len(pct) < 2:
        raise ValueError("malformed .dic: expected two '%' delimiter lines")
    header = lines[pct[0] + 1:pct[1]]
    idx2name = {}
    for ln in header:
        if not ln.strip():
            continue
        parts = ln.split()
        idx2name[parts[0]] = parts[1]
    cats = {name: {"id": int(cid), "patterns": []} for cid, name in idx2name.items()}
    for ln in lines[pct[1] + 1:]:
        if not ln.strip():
            continue
        toks = ln.split()
        k = len(toks)
        while k > 0 and toks[k - 1].isdigit():
            k -= 1
        term = " ".join(toks[:k]) if k > 0 else toks[0]
        ids = toks[k:] if k > 0 else toks[1:]
        for cid in ids:
            name = idx2name.get(cid)
            if name:
                cats[name]["patterns"].append(term)
    return {"categories": cats,
            "category_index": {str(v["id"]): k for k, v in cats.items()}}


def apply_mfd_overrides(expanded: dict, overrides: dict, vocab: Counter, min_freq: int):
    """Apply curation removals/additions to the expanded MFD sets.

    Returns (curated_expanded, audit_rows, sensitivity_sets). The raw input dict
    is not mutated.
    """
    vocab_kept = {w for w, c in vocab.items() if c >= min_freq}
    curated = {c: set(v) for c, v in expanded.items()}
    audit = [["category", "token", "action", "reason"]]
    for cat, toks in (overrides.get("remove") or {}).items():
        for t in toks:
            if t in curated.get(cat, set()):
                curated[cat].discard(t)
                audit.append([cat, t, "remove", "mfd_overrides.remove"])
    for cat, toks in (overrides.get("add") or {}).items():
        curated.setdefault(cat, set())
        for t in toks:
            if t in vocab_kept and t not in curated[cat]:
                curated[cat].add(t)
                audit.append([cat, t, "add", "mfd_overrides.add (reclassification)"])
    sens = {}
    for cat, toks in (overrides.get("sensitivity_exclude") or {}).items():
        present = sorted(t for t in toks if t in curated.get(cat, set()))
        sens[cat] = present
        for t in present:
            audit.append([cat, t, "sensitivity_exclude", "mfd_overrides.sensitivity_exclude"])
    return {c: sorted(v) for c, v in curated.items()}, audit, sens


def expand_mfd(mfd: dict, vocab: Counter, min_freq: int) -> dict:
    """Expand wildcard stems against the lexical vocabulary (freq >= min_freq)."""
    vocab_kept = {w for w, c in vocab.items() if c >= min_freq}
    expanded = {}
    for name, d in mfd["categories"].items():
        matches = set()
        for pat in d["patterns"]:
            p = pat.lower().strip()
            if p.endswith("*"):
                stem = p[:-1]
                if not stem:
                    continue
                matches.update(w for w in vocab_kept if w.startswith(stem))
            else:
                if p in vocab_kept:
                    matches.add(p)
        expanded[name] = sorted(matches)
    return expanded


def build_policy(norm, vocab: Counter, min_freq: int, acronym_overrides: dict | None = None):
    from DS518.scripts.policy_keywords_seed import POLICY_SEED
    acronym_overrides = acronym_overrides or {}
    vocab_kept = {w for w, c in vocab.items() if c >= min_freq}
    policy = {}
    review_rows = []
    for cat, terms in POLICY_SEED.items():
        singles, phrases = [], []
        for term, prov in terms.items():
            ov = acronym_overrides.get(term.lower())
            if ov is not None:
                for tok in ov:
                    singles.append(tok)
                    review_rows.append([cat, term, prov + " [acronym_override]", tok,
                                        "in_vocab" if tok in vocab_kept
                                        else "not_in_vocab(freq<%d)" % min_freq])
                continue
            lemmas = norm(term)
            if not lemmas:
                review_rows.append([cat, term, prov, "", "DROPPED_EMPTY_AFTER_LEMMA"])
                continue
            if len(lemmas) == 1:
                tok = lemmas[0]
                in_vocab = tok in vocab_kept
                singles.append(tok)
                review_rows.append([cat, term, prov, tok,
                                    "in_vocab" if in_vocab else "not_in_vocab(freq<%d)" % min_freq])
            else:
                phrases.append(lemmas)
                review_rows.append([cat, term, prov, " ".join(lemmas), "phrase(ngram)"])
        policy[cat] = {"single_tokens": sorted(set(singles)),
                       "phrases": [p for p in phrases]}
    return policy, review_rows


def stage_dicts(cfg, args, log, run_id):
    paths = cfg["paths"]
    dicts_dir = C.resolve(paths["dictionaries_dir"])
    dropped = set(pq.read_table(C.resolve(paths["dropped_ids"])).column("doc_id").to_pylist())
    log.info("loaded_drops", n=len(dropped))

    vocab = build_vocab(dropped, log)
    C.write_json_atomic({"min_freq": cfg["mfd2"]["vocab_min_corpus_freq"],
                         "vocab_size_total": len(vocab),
                         "vocab_size_kept": sum(1 for c in vocab.values()
                                                if c >= cfg["mfd2"]["vocab_min_corpus_freq"])},
                        dicts_dir / "lexical_vocab_summary.json")

    fetch_mfd(cfg["mfd2"]["osf_url"], cfg["mfd2"]["raw_path"], log)
    mfd = parse_dic(cfg["mfd2"]["raw_path"])
    C.write_json_atomic(mfd, dicts_dir / "mfd2.json")
    min_freq = cfg["mfd2"]["vocab_min_corpus_freq"]
    expanded_raw = expand_mfd(mfd, vocab, min_freq)
    C.write_json_atomic(expanded_raw, dicts_dir / "mfd2_expanded_raw.json")

    tok2cats = defaultdict(list)
    for cat, toks in expanded_raw.items():
        for t in toks:
            tok2cats[t].append(cat)
    cross = {t: cats for t, cats in tok2cats.items() if len(cats) > 1}
    cl_rows = [["token", "n_categories", "categories", "corpus_freq"]]
    for t in sorted(cross, key=lambda x: (-len(cross[x]), x)):
        cl_rows.append([t, len(cross[t]), "; ".join(sorted(cross[t])), vocab.get(t, 0)])
    _write_csv(dicts_dir / "mfd2_crosslisting_audit.csv", cl_rows)

    overrides = C.load_config(cfg["mfd_overrides_path"]) if cfg.get("mfd_overrides_path") else {}
    expanded, curation_audit, sens_sets = apply_mfd_overrides(
        expanded_raw, overrides, vocab, min_freq)
    C.write_json_atomic(expanded, dicts_dir / "mfd2_expanded.json")
    _write_csv(dicts_dir / "mfd2_curation_audit.csv", curation_audit)
    C.write_json_atomic(sens_sets, dicts_dir / "mfd2_sensitivity_sets.json")

    cat_sizes = {c: len(expanded[c]) for c in expanded}
    C.write_json_atomic(
        {"multi_category_policy": overrides.get("multi_category_policy", "count_in_all"),
         "category_sizes": cat_sizes,
         "n_cross_listed_tokens": len(cross),
         "note": ("Stored <cat>_score is length-normalised (count / lexical_token_count). "
                  "Cross-category comparisons must account for these sizes (e.g. divide by "
                  "category_size); within-category time-series (H2 ITS) are size-invariant.")},
        dicts_dir / "mfd2_category_sizes.json")
    log.info("mfd_parsed", categories=len(mfd["categories"]),
             expanded_total=sum(len(v) for v in expanded.values()),
             cross_listed=len(cross), curation_changes=len(curation_audit) - 1)

    lo, hi = cfg["mfd2"]["min_vocab_matches"], cfg["mfd2"]["max_vocab_matches"]
    review = [["category", "n_patterns", "n_expanded_vocab_tokens", "flag", "sample_terms"]]
    out_of_bounds = []
    for name in sorted(mfd["categories"]):
        n_exp = len(expanded[name])
        flag = "OK"
        if n_exp < lo:
            flag = "BELOW_MIN(<%d)" % lo
            out_of_bounds.append((name, n_exp))
        elif n_exp > hi:
            flag = "ABOVE_MAX(>%d)" % hi
            out_of_bounds.append((name, n_exp))
        review.append([name, len(mfd["categories"][name]["patterns"]), n_exp, flag,
                       "; ".join(expanded[name][:15])])
    _write_csv(dicts_dir / "mfd2_review.csv", review)

    norm = _lexical_normalizer(cfg["spacy_model"])
    policy, policy_review = build_policy(norm, vocab, cfg["policy"]["vocab_min_corpus_freq"],
                                        acronym_overrides=cfg["policy"].get("acronym_overrides"))
    policy_out = {"version": cfg["policy"]["version"], "categories": policy}
    C.write_json_atomic(policy_out, dicts_dir / "policy_keywords_v0.1.json")
    _write_csv(dicts_dir / "policy_keywords_for_review.csv",
               [["category", "term", "provenance", "lemmatised", "status"]] + policy_review)
    log.info("policy_built", categories=len(policy),
             singles=sum(len(v["single_tokens"]) for v in policy.values()),
             phrases=sum(len(v["phrases"]) for v in policy.values()))

    for f in ["mfd2.json", "mfd2_expanded.json", "mfd2_expanded_raw.json",
              "policy_keywords_v0.1.json", "mfd2_sensitivity_sets.json"]:
        p = dicts_dir / f
        json.loads(p.read_text())
    return mfd, expanded, policy, out_of_bounds, dicts_dir


def _write_csv(path, rows):
    path = C.resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    os.replace(tmp, path)


def stage_score(cfg, args, log, run_id):
    paths = cfg["paths"]
    dicts_dir = C.resolve(paths["dictionaries_dir"])
    out_dir = C.resolve(paths["out_dir"])
    dropped = set(pq.read_table(C.resolve(paths["dropped_ids"])).column("doc_id").to_pylist())

    expanded = json.loads((dicts_dir / "mfd2_expanded.json").read_text())
    policy = json.loads((dicts_dir / "policy_keywords_v0.1.json").read_text())["categories"]
    mfd_cats = sorted(expanded)
    pol_cats = sorted(policy)

    mfd_tok2cat = defaultdict(list)
    for cat in mfd_cats:
        for tok in expanded[cat]:
            mfd_tok2cat[tok].append(cat)
    pol_tok2cat = defaultdict(list)
    pol_phrases = defaultdict(list)  # length -> list[(tuple, cat)]
    for cat in pol_cats:
        for tok in policy[cat]["single_tokens"]:
            pol_tok2cat[tok].append(cat)
        for ph in policy[cat]["phrases"]:
            pol_phrases[len(ph)].append((tuple(ph), cat))
    phrase_lengths = sorted(pol_phrases)
    pol_phrase_set = {n: {t: cat for t, cat in pol_phrases[n]} for n in phrase_lengths}

    reliability_min = int(cfg["scoring"]["reliability_min_tokens"])

    # join metadata for partition cols + created_utc
    meta = C.read_table("data/processed/metadata",
                        columns=["id", "document_type", "subreddit", "window", "created_utc"])
    mdt = dict(zip(meta.column("id").to_pylist(), meta.column("document_type").to_pylist()))
    msub = dict(zip(meta.column("id").to_pylist(), meta.column("subreddit").to_pylist()))
    mwin = dict(zip(meta.column("id").to_pylist(), meta.column("window").to_pylist()))
    mcre = dict(zip(meta.column("id").to_pylist(), meta.column("created_utc").to_pylist()))

    ds = C.load_dataset("data/processed/text_lexical")
    mfd_rows = {c + "_count": [] for c in mfd_cats}
    mfd_rows.update({c + "_score": [] for c in mfd_cats})
    pol_rows = {c + "_count": [] for c in pol_cats}
    pol_rows.update({c + "_score": [] for c in pol_cats})
    base = {"doc_id": [], "document_type": [], "subreddit": [], "window": [],
            "created_utc": [], "lexical_token_count": [], "reliability_flag": []}
    # per-category match accumulators for the report
    mfd_total = Counter()
    mfd_docs = Counter()
    pol_total = Counter()
    pol_docs = Counter()
    top_tokens_mfd = {c: Counter() for c in mfd_cats}
    top_tokens_pol = {c: Counter() for c in pol_cats}

    n = 0
    for batch in ds.scanner(columns=["id", "text_lexical"], batch_size=20000).to_batches():
        ids = batch.column("id").to_pylist()
        txt = batch.column("text_lexical").to_pylist()
        for doc_id, t in zip(ids, txt):
            if doc_id in dropped:
                continue
            toks = t.split() if t else []
            ltc = len(toks)
            base["doc_id"].append(doc_id)
            base["document_type"].append(mdt.get(doc_id))
            base["subreddit"].append(msub.get(doc_id))
            base["window"].append(mwin.get(doc_id))
            base["created_utc"].append(int(mcre.get(doc_id)) if mcre.get(doc_id) is not None else 0)
            base["lexical_token_count"].append(ltc)
            base["reliability_flag"].append(ltc < reliability_min)

            mc = Counter()
            pc = Counter()
            for tok in toks:
                for cat in mfd_tok2cat.get(tok, ()):
                    mc[cat] += 1
                    top_tokens_mfd[cat][tok] += 1
                for cat in pol_tok2cat.get(tok, ()):
                    pc[cat] += 1
                    top_tokens_pol[cat][tok] += 1
            for L in phrase_lengths:
                if ltc < L:
                    continue
                pset = pol_phrase_set[L]
                for i in range(ltc - L + 1):
                    cat = pset.get(tuple(toks[i:i + L]))
                    if cat is not None:
                        pc[cat] += 1
                        top_tokens_pol[cat][" ".join(toks[i:i + L])] += 1

            for c in mfd_cats:
                cnt = mc.get(c, 0)
                mfd_rows[c + "_count"].append(cnt)
                mfd_rows[c + "_score"].append(np.nan if ltc == 0 else cnt / ltc)
                mfd_total[c] += cnt
                if cnt > 0:
                    mfd_docs[c] += 1
            for c in pol_cats:
                cnt = pc.get(c, 0)
                pol_rows[c + "_count"].append(cnt)
                pol_rows[c + "_score"].append(np.nan if ltc == 0 else cnt / ltc)
                pol_total[c] += cnt
                if cnt > 0:
                    pol_docs[c] += 1
            n += 1
        if n and n % 200000 == 0:
            log.info("score_progress", scored=n)
    log.info("scored", docs=n)

    _write_scores(out_dir / "mfd2_scores.parquet", base, mfd_cats, mfd_rows)
    _write_scores(out_dir / "policy_scores.parquet", base, pol_cats, pol_rows)
    log.info("wrote_scores", n=n)

    _score_report(cfg, n, mfd_cats, pol_cats, mfd_total, mfd_docs, pol_total, pol_docs,
                  top_tokens_mfd, top_tokens_pol, base, dicts_dir)
    return n


def _write_scores(path, base, cats, cat_rows):
    fields = [("doc_id", pa.string()), ("document_type", pa.string()),
              ("subreddit", pa.string()), ("window", pa.string()),
              ("created_utc", pa.int64()), ("lexical_token_count", pa.int32()),
              ("reliability_flag", pa.bool_())]
    data = {"doc_id": base["doc_id"], "document_type": base["document_type"],
            "subreddit": base["subreddit"], "window": base["window"],
            "created_utc": base["created_utc"],
            "lexical_token_count": pa.array(base["lexical_token_count"], pa.int32()),
            "reliability_flag": base["reliability_flag"]}
    for c in cats:
        fields.append((c + "_count", pa.int32()))
        data[c + "_count"] = pa.array(cat_rows[c + "_count"], pa.int32())
    for c in cats:
        fields.append((c + "_score", pa.float32()))
        data[c + "_score"] = pa.array(cat_rows[c + "_score"], pa.float32())
    tbl = pa.table(data, schema=pa.schema(fields))
    C.write_parquet_atomic(tbl, path)


def _score_report(cfg, n, mfd_cats, pol_cats, mfd_total, mfd_docs, pol_total, pol_docs,
                  top_mfd, top_pol, base, dicts_dir):
    import hashlib
    def dhash(f):
        return hashlib.sha256((dicts_dir / f).read_bytes()).hexdigest()[:16]
    md = ["# Lexical Scores Report (Task 4)", "",
          f"- Documents scored (retained minus near-dup drops): {n:,}",
          f"- Reliability threshold: lexical_token_count < {cfg['scoring']['reliability_min_tokens']}",
          f"- Dictionary hashes: mfd2_expanded.json `{dhash('mfd2_expanded.json')}`, "
          f"policy_keywords_v0.1.json `{dhash('policy_keywords_v0.1.json')}`", "",
          "## MFD 2.0 categories", "",
          "Cross-category comparisons must be size-aware (see "
          "`mfd2_category_sizes.json` and docs/methodology/lexical_scoring_decisions.md).", "",
          "| category | dict size | total matches | docs with >=1 | share of docs | top tokens |",
          "|---|---:|---:|---:|---:|---|"]
    try:
        cat_sizes = json.loads((dicts_dir / "mfd2_category_sizes.json").read_text())["category_sizes"]
    except Exception:
        cat_sizes = {}
    for c in mfd_cats:
        share = mfd_docs[c] / n if n else 0
        top = "; ".join(f"{w}({k})" for w, k in top_mfd[c].most_common(8))
        md.append(f"| {c} | {cat_sizes.get(c, '?')} | {mfd_total[c]:,} | {mfd_docs[c]:,} | "
                  f"{share:.3f} | {top} |")
    md += ["", "## Policy categories", "",
           "| category | total matches | docs with >=1 | share of docs | top tokens |",
           "|---|---:|---:|---:|---|"]
    for c in pol_cats:
        share = pol_docs[c] / n if n else 0
        top = "; ".join(f"{w}({k})" for w, k in top_pol[c].most_common(8))
        md.append(f"| {c} | {pol_total[c]:,} | {pol_docs[c]:,} | {share:.3f} | {top} |")
    # reliability coverage per cell
    cell = Counter()
    cell_unrel = Counter()
    for i in range(len(base["doc_id"])):
        key = (base["document_type"][i], base["subreddit"][i], base["window"][i])
        cell[key] += 1
        if base["reliability_flag"][i]:
            cell_unrel[key] += 1
    md += ["", "## Reliability coverage (share below threshold) per cell", "",
           "| document_type | subreddit | window | n | share_unreliable |",
           "|---|---|---|---:|---:|"]
    for key in sorted(cell):
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | {cell[key]:,} | "
                  f"{cell_unrel[key]/cell[key]:.3f} |")
    report_md = "\n".join(md) + "\n"
    C.write_text_atomic(report_md, C.resolve(cfg["paths"]["reports_dir"]) / "lexical_scores_report.md")
    C.write_json_atomic(
        {"docs_scored": n,
         "mfd": {c: {"total": mfd_total[c], "docs_ge1": mfd_docs[c]} for c in mfd_cats},
         "policy": {c: {"total": pol_total[c], "docs_ge1": pol_docs[c]} for c in pol_cats}},
        C.resolve(cfg["paths"]["reports_dir"]) / "lexical_scores_report.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Task 4 — lexical scoring")
    ap.add_argument("--config", default="config/lexical.yaml")
    ap.add_argument("--stage", default="all", choices=["dicts", "score", "all"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm-dicts", action="store_true",
                    help="acknowledge Gate G3 dictionary review and run scoring")
    args = ap.parse_args(argv)

    cfg = C.load_config(args.config)
    run_id = C.gen_run_id()
    started_at = C.utc_now_iso()
    log = C.JsonLogger("data/logs/%s.log" % TASK, run_id, TASK)
    log.info("start", stage=args.stage, config=args.config)

    if args.stage in ("dicts", "all"):
        mfd, expanded, policy, oob, dicts_dir = stage_dicts(cfg, args, log, run_id)
        oob_msg = ("; ".join(f"{n}={c}" for n, c in oob)) if oob else "none"
        summary = (
            f"G3 dictionary review required before scoring. MFD has "
            f"{len(mfd['categories'])} categories; policy has {len(policy)}. "
            f"MFD categories outside the configured expansion range: {oob_msg}. "
            "Review data/dictionaries/mfd2_review.csv and "
            "policy_keywords_for_review.csv, then run the score stage."
        )
        C.write_halt(run_id, TASK, "dictionaries_built_gate_G3",
                     {"mfd_categories": len(mfd["categories"]),
                      "mfd_out_of_bounds": oob,
                      "policy_categories": len(policy),
                      "review_files": ["data/dictionaries/mfd2_review.csv",
                                       "data/dictionaries/policy_keywords_for_review.csv"]},
                     summary=summary, gate_id="G3", awaiting_human_ack=True)
        log.info("gate_G3", out_of_bounds=oob)
        print(f"G3 review: {len(mfd['categories'])} MFD categories "
              f"({oob_msg} out of bounds), {len(policy)} policy categories. "
              "See data/dictionaries/*_review.csv.")
        if args.stage == "dicts" or not args.confirm_dicts:
            print("HALTED at G3. Re-run with --stage score --force (or --confirm-dicts) to score.")
            return 0

    if args.stage in ("score", "all"):
        n = stage_score(cfg, args, log, run_id)
        finished_at = C.utc_now_iso()
        C.write_manifest(TASK, run_id, args.config, started_at, finished_at,
                         input_counts={"scored_corpus": n},
                         output_counts={"mfd2_scores": n, "policy_scores": n},
                         parameter_dump={"reliability_min_tokens": cfg["scoring"]["reliability_min_tokens"],
                                         "vocab_min_corpus_freq": cfg["mfd2"]["vocab_min_corpus_freq"]})
        print(f"Task 4 scoring complete: {n:,} docs scored. "
              f"Outputs in {cfg['paths']['out_dir']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
