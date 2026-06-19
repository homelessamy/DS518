#!/usr/bin/env python3
"""Measure dictionary and baseline-score overlap between MFD and policy terms."""
from __future__ import annotations
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

BASELINE = "window_1_pre_invasion"
RELIABILITY_MIN = 10
FOUNDATIONS = ["care", "fairness", "loyalty", "authority", "sanctity"]


def main() -> int:
    dd = C.resolve("data/dictionaries")
    expanded = json.loads((dd / "mfd2_expanded.json").read_text())
    policy = json.loads((dd / "policy_keywords_v0.1.json").read_text())["categories"]
    dropped = set(pq.read_table(
        "data/processed/near_duplicates/dropped_ids.parquet").column("doc_id").to_pylist())

    pol_singles = {c: set(policy[c]["single_tokens"]) for c in policy}
    overlap = []
    flagged_terms = ["blackmail", "coercion", "defense", "defence", "military"]
    for mc, mtoks in expanded.items():
        ms = set(mtoks)
        for pc, ps in pol_singles.items():
            shared = sorted(ms & ps)
            if shared:
                overlap.append({"mfd_category": mc, "policy_category": pc,
                                "shared_tokens": shared, "n": len(shared)})
    flagged = {t: {"mfd": sorted(c for c in expanded if t in expanded[c]),
                   "policy": sorted(c for c in pol_singles if t in pol_singles[c])}
               for t in flagged_terms}

    mfd_tok2f = defaultdict(set)
    for cat, toks in expanded.items():
        f = cat.split(".")[0]
        for t in toks:
            mfd_tok2f[t].add(f)
    pol_tok2c = defaultdict(set)
    pol_phrases = defaultdict(list)
    for c in policy:
        for t in policy[c]["single_tokens"]:
            pol_tok2c[t].add(c)
        for ph in policy[c]["phrases"]:
            pol_phrases[len(ph)].append((tuple(ph), c))
    plens = sorted(pol_phrases)
    pol_phrase_map = {n: {t: c for t, c in pol_phrases[n]} for n in plens}
    pol_cats = sorted(policy)

    lex = C.load_dataset("data/processed/text_lexical")
    meta = C.read_table("data/processed/metadata", columns=["id", "window"])
    win = dict(zip(meta.column("id").to_pylist(), meta.column("window").to_pylist()))

    found_rows = {f: [] for f in FOUNDATIONS}
    pol_rows = {c: [] for c in pol_cats}
    n = 0
    for b in lex.scanner(columns=["id", "text_lexical"], batch_size=30000).to_batches():
        for doc_id, t in zip(b.column("id").to_pylist(), b.column("text_lexical").to_pylist()):
            if doc_id in dropped or win.get(doc_id) != BASELINE:
                continue
            toks = t.split() if t else []
            if len(toks) < RELIABILITY_MIN:
                continue
            ltc = len(toks)
            fc = Counter()
            pc = Counter()
            for tok in toks:
                for f in mfd_tok2f.get(tok, ()):
                    fc[f] += 1
                for c in pol_tok2c.get(tok, ()):
                    pc[c] += 1
            for L in plens:
                if ltc < L:
                    continue
                pm = pol_phrase_map[L]
                for i in range(ltc - L + 1):
                    c = pm.get(tuple(toks[i:i + L]))
                    if c is not None:
                        pc[c] += 1
            for f in FOUNDATIONS:
                found_rows[f].append(fc.get(f, 0) / ltc)
            for c in pol_cats:
                pol_rows[c].append(pc.get(c, 0) / ltc)
            n += 1

    corr = []
    for f in FOUNDATIONS:
        fv = np.array(found_rows[f])
        for c in pol_cats:
            cv = np.array(pol_rows[c])
            if fv.std() == 0 or cv.std() == 0:
                rho, p = float("nan"), float("nan")
            else:
                rho, p = spearmanr(fv, cv)
            corr.append({"foundation": f, "policy_category": c,
                         "spearman_rho": round(float(rho), 4),
                         "p_value": float(p)})

    report = {"baseline_window": BASELINE, "n_docs_reliable": n,
              "reliability_min_tokens": RELIABILITY_MIN,
              "dictionary_overlap": overlap, "flagged_terms": flagged,
              "spearman": corr}
    C.write_json_atomic(report, "data/reports/lexical_overlap_diagnostic.json")

    md = ["# H2×H3 Lexical-Overlap Diagnostic (Task 4 audit)", "",
          f"Baseline window: `{BASELINE}`; reliable docs (≥{RELIABILITY_MIN} lexical tokens): {n:,}",
          "", "## 1. Flagged shared terms (double-counted across H2 and H3)", "",
          "| term | MFD categories | policy categories |", "|---|---|---|"]
    for t, d in flagged.items():
        md.append(f"| {t} | {', '.join(d['mfd']) or '—'} | {', '.join(d['policy']) or '—'} |")
    md += ["", "## 2. All MFD↔policy shared single tokens", "",
           "| MFD category | policy category | n | tokens |", "|---|---|---:|---|"]
    for o in sorted(overlap, key=lambda x: -x["n"]):
        md.append(f"| {o['mfd_category']} | {o['policy_category']} | {o['n']} | "
                  f"{', '.join(o['shared_tokens'])} |")
    md += ["", "## 3. Spearman correlations: MFD foundation × policy category (baseline)", "",
           "Foundation score = (virtue+vice matches)/tokens; policy score = matches/tokens.",
           "", "| foundation | policy category | Spearman ρ | p |", "|---|---|---:|---:|"]
    for r in sorted(corr, key=lambda x: -abs(x["spearman_rho"]) if x["spearman_rho"]==x["spearman_rho"] else 0):
        md.append(f"| {r['foundation']} | {r['policy_category']} | {r['spearman_rho']} | "
                  f"{r['p_value']:.2e} |")
    C.write_text_atomic("\n".join(md) + "\n", "data/reports/lexical_overlap_diagnostic.md")
    print(f"Diagnostic complete: {n:,} baseline docs and {len(overlap)} overlap pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
