#!/usr/bin/env python3
"""Score pro-action and fatalist stance with a lemma-aligned lexicon."""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "preprocess"))
import DS518.scripts.common as C  # noqa: E402

TASK = "h2_stance"
POLES = ["pro_action", "fatalism"]
SENS_POLE = "fatalism_sens"


def lexical_normalizer(spacy_model: str):
    """Lemmatize a term with the lexical-track normalizer."""
    import text_utils as TU
    nlp = TU.get_nlp(spacy_model)
    eng = TU.english_stopwords(spacy_model)
    reddit = TU.load_reddit_stopwords(str(C.resolve("config/reddit_stopwords.txt")))

    def norm(term: str) -> list[str]:
        doc = nlp(term)
        return TU.normalize_lexical_from_doc(doc, eng_stopwords=eng,
                                             reddit_stopwords=reddit).split()
    return norm


def build_lexicon(cfg, norm, vocab: Counter):
    """Return (pole->set(lemma tokens), review_rows). Multi-token lemmas are skipped
    (the lexicon is single-token by design) with a logged review row."""
    review = [["pole", "term", "lemma", "in_vocab", "corpus_freq", "status"]]
    min_freq = int(cfg["scoring"]["vocab_min_corpus_freq"])
    pole_tokens = {p: set() for p in POLES}
    for pole in POLES:
        for term in cfg["lexicon"][pole]:
            lemmas = norm(term)
            if len(lemmas) == 0:
                review.append([pole, term, "", "", 0, "DROPPED_EMPTY_AFTER_LEMMA"])
                continue
            if len(lemmas) > 1:
                review.append([pole, term, " ".join(lemmas), "", 0, "SKIPPED_MULTITOKEN"])
                continue
            tok = lemmas[0]
            freq = vocab.get(tok, 0)
            pole_tokens[pole].add(tok)
            review.append([pole, term, tok, tok in vocab, freq,
                           "in_vocab" if freq >= min_freq else "low_freq(<%d)" % min_freq])
    exclude_tokens = set()
    for term in cfg.get("sensitivity_exclude", {}).get("fatalism", []):
        lemmas = norm(term)
        if len(lemmas) != 1:
            review.append(["fatalism_sens_exclude", term, " ".join(lemmas), "", 0,
                           "DROPPED_INVALID_AFTER_LEMMA"])
            continue
        tok = lemmas[0]
        exclude_tokens.add(tok)
        freq = vocab.get(tok, 0)
        review.append(["fatalism_sens_exclude", term, tok, tok in vocab, freq,
                       "EXCLUDED_FROM_SENSITIVITY"])
    pole_tokens[SENS_POLE] = pole_tokens["fatalism"] - exclude_tokens
    overlap = pole_tokens["pro_action"] & pole_tokens["fatalism"]
    return pole_tokens, review, sorted(overlap)


def build_vocab_and_score(cfg, pole_tokens, want_keys, log):
    """Build the panel vocabulary and stance scores in one pass."""
    import numpy as np
    import pyarrow as pa

    tok2poles = {}
    for pole, toks in pole_tokens.items():
        for t in toks:
            tok2poles.setdefault(t, []).append(pole)
    reliability_min = int(cfg["scoring"]["reliability_min_tokens"])

    ds = C.load_dataset(cfg["paths"]["text_lexical_dir"])
    vocab = Counter()
    base = {"doc_id": [], "document_type": [], "subreddit": [], "created_utc": [],
            "time_index": [], "lexical_token_count": [], "reliability_flag": []}
    score_poles = POLES + [SENS_POLE]
    counts = {p: [] for p in score_poles}
    scores = {p: [] for p in score_poles}
    net = []
    net_sens = []
    top = {p: Counter() for p in score_poles}
    pole_total = Counter()
    pole_docs = Counter()

    n = 0
    for batch in ds.scanner(columns=["id", "text_lexical"], batch_size=20000).to_batches():
        ids = batch.column("id").to_pylist()
        txt = batch.column("text_lexical").to_pylist()
        for doc_id, t in zip(ids, txt):
            k = want_keys.get(doc_id)
            if k is None:
                continue
            toks = t.split() if t else []
            ltc = len(toks)
            vocab.update(toks)
            pc = Counter()
            for w in toks:
                for pole in tok2poles.get(w, []):
                    pc[pole] += 1
                    top[pole][w] += 1
            base["doc_id"].append(doc_id)
            base["document_type"].append(k["document_type"])
            base["subreddit"].append(k["subreddit"])
            base["created_utc"].append(int(k["created_utc"]))
            base["time_index"].append(int(k["time_index"]))
            base["lexical_token_count"].append(ltc)
            base["reliability_flag"].append(ltc < reliability_min)
            ps = {}
            for p in score_poles:
                cnt = pc.get(p, 0)
                counts[p].append(cnt)
                sc = (np.nan if ltc == 0 else cnt / ltc)
                scores[p].append(sc)
                ps[p] = 0.0 if ltc == 0 else cnt / ltc
                pole_total[p] += cnt
                if cnt > 0:
                    pole_docs[p] += 1
            net.append(ps["pro_action"] - ps["fatalism"])
            net_sens.append(ps["pro_action"] - ps[SENS_POLE])
            n += 1
        if n and n % 200000 == 0:
            log.info("score_progress", scored=n)
    log.info("scored", docs=n)

    cols = {
        "doc_id": pa.array(base["doc_id"], pa.string()),
        "document_type": pa.array(base["document_type"], pa.string()),
        "subreddit": pa.array(base["subreddit"], pa.string()),
        "created_utc": pa.array(base["created_utc"], pa.int64()),
        "time_index": pa.array(base["time_index"], pa.int8()),
        "lexical_token_count": pa.array(base["lexical_token_count"], pa.int32()),
        "reliability_flag": pa.array(base["reliability_flag"], pa.bool_()),
    }
    for p in POLES:
        cols[p + "_count"] = pa.array(counts[p], pa.int32())
    for p in POLES:
        cols[p + "_score"] = pa.array(scores[p], pa.float32())
    cols["stance_score"] = pa.array(net, pa.float32())
    cols[SENS_POLE + "_count"] = pa.array(counts[SENS_POLE], pa.int32())
    cols[SENS_POLE + "_score"] = pa.array(scores[SENS_POLE], pa.float32())
    cols["stance_score_sens"] = pa.array(net_sens, pa.float32())
    return pa.table(cols), vocab, top, pole_total, pole_docs, n


def pilot_sanity_check(cfg, table, log):
    """Validate primary and sensitivity stance scores against pilot labels."""
    try:
        from openpyxl import load_workbook
        import numpy as np
        wb = load_workbook(C.resolve(cfg["paths"]["pilot_coder_a"]), data_only=True)
        ws = wb.active
        hdr = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
        di = {h: i for i, h in enumerate(hdr)}
        lab = {}
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row[di["doc_id"]] is None:
                continue
            lab[str(row[di["doc_id"]])] = (str(row[di["stance"]]).strip().upper()
                                           if row[di["stance"]] is not None else None)
        m = {"PRO_ACTION": 1.0, "NEUTRAL": 0.0, "FATALIST": -1.0}
        ids = table.column("doc_id").to_pylist()
        def check(column):
            score_by = dict(zip(ids, table.column(column).to_pylist()))
            xs, ys, by_label = [], [], {k: [] for k in m}
            for d, label in lab.items():
                if label in m and d in score_by:
                    xs.append(m[label])
                    ys.append(float(score_by[d]))
                    by_label[label].append(float(score_by[d]))
            result = {"n_matched": len(xs),
                      "mean_net_stance_by_label": {
                          k: (float(np.mean(v)) if v else None) for k, v in by_label.items()}}
            if len(xs) >= 10:
                from scipy.stats import spearmanr
                rho, p = spearmanr(xs, ys)
                result["spearman_rho"] = float(rho)
                result["spearman_p"] = float(p)
            return result

        out = check("stance_score")
        sens = check("stance_score_sens")
        out["sensitivity"] = sens
        if "spearman_rho" in out and "spearman_rho" in sens:
            out["rho_change_sens_minus_primary"] = sens["spearman_rho"] - out["spearman_rho"]
        log.info("pilot_sanity", n_matched=out["n_matched"],
                 spearman_rho=out.get("spearman_rho"),
                 spearman_rho_sens=sens.get("spearman_rho"),
                 rho_change=out.get("rho_change_sens_minus_primary"))
        return out
    except Exception as e:
        log.warn("pilot_sanity_failed", error=str(e))
        return {"error": str(e)}


def main(argv=None) -> int:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description="H2 stance lexical scoring")
    ap.add_argument("--config", default="config/stance.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    cfg = C.load_config(args.config)
    run_id = C.gen_run_id()
    started = C.utc_now_iso()
    log = C.JsonLogger("data/logs/%s.log" % TASK, run_id, TASK)
    out_dir = C.resolve(cfg["paths"]["out_dir"])
    out_path = out_dir / "stance_scores.parquet"
    if out_path.exists() and not args.force:
        raise FileExistsError(f"{out_path} exists; pass --force.")

    fs = pq.read_table(cfg["paths"]["frame_scores"],
                       columns=["doc_id", "document_type", "subreddit", "created_utc", "time_index"],
                       filters=[("subreddit", "in", cfg["climate_subreddits"])])
    want_keys = {r["doc_id"]: r for r in fs.to_pylist()}
    log.info("panel", n=len(want_keys))

    norm = lexical_normalizer(cfg["spacy_model"])
    # Frequencies are added to the review after the scoring pass builds the vocabulary.
    pole_tokens, review, overlap = build_lexicon(cfg, norm, Counter())
    if overlap:
        log.warn("pole_overlap", tokens=overlap)
    log.info("lexicon", pro_action=len(pole_tokens["pro_action"]),
             fatalism=len(pole_tokens["fatalism"]),
             fatalism_sens=len(pole_tokens[SENS_POLE]), overlap=len(overlap))

    table, vocab, top, pole_total, pole_docs, n = build_vocab_and_score(
        cfg, pole_tokens, want_keys, log)
    C.write_parquet_atomic(table, out_path)

    _, review, _ = build_lexicon(cfg, norm, vocab)
    rev_path = out_dir / "stance_lexicon_review.csv"
    import csv as _csv
    rev_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rev_path, "w", newline="", encoding="utf-8") as fh:
        _csv.writer(fh).writerows(review)

    sanity = pilot_sanity_check(cfg, table, log)
    net = table.column("stance_score").to_pylist()
    import numpy as np
    diag = {
        "run_id": run_id, "version": cfg["version"], "n_scored": n,
        "lexicon_sizes": {p: len(pole_tokens[p]) for p in POLES + [SENS_POLE]},
        "pole_overlap_tokens": overlap,
        "pole_total_matches": {p: int(pole_total[p]) for p in POLES + [SENS_POLE]},
        "pole_docs_ge1": {p: int(pole_docs[p]) for p in POLES + [SENS_POLE]},
        "mean_stance_score": float(np.nanmean(net)),
        "mean_stance_score_sens": float(np.nanmean(table.column("stance_score_sens").to_pylist())),
        "top_tokens": {p: top[p].most_common(15) for p in POLES + [SENS_POLE]},
        "sensitivity_exclude": cfg.get("sensitivity_exclude", {}),
        "pilot_sanity_check": sanity,
    }
    C.write_json_atomic(diag, out_dir / "stance_diagnostic.json")
    finished = C.utc_now_iso()
    C.write_manifest("h2_stance", run_id, args.config, started, finished,
                     input_counts={"panel_docs": len(want_keys)}, output_counts={"scored": n},
                     parameter_dump={"poles": POLES, "version": cfg["version"]},
                     extra={"diagnostic": diag})
    print(f"stance scored: {n} docs; pro_action {pole_docs['pro_action']:,} docs / "
          f"fatalism {pole_docs['fatalism']:,} docs; "
          f"sanity={sanity.get('spearman_rho')} / sens={sanity.get('sensitivity', {}).get('spearman_rho')}; "
          f"-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
