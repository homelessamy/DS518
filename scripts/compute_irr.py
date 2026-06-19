#!/usr/bin/env python3
"""Compute bootstrapped Krippendorff alpha for the pilot coding axes."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

TASK = "task2_irr"
SEED = 42
N_BOOT = 1000

FIELDS = {
    "primary_frame": "nominal",
    "stance": "nominal",
    "E1_threat": "nominal",
    "E2_referent": "nominal",
    "E3_measures": "nominal",
}
TARGETS = {
    "primary_frame": 0.67,
    "stance": 0.60,
    "E1_threat": 0.55,
    "E2_referent": 0.55,
    "E3_measures": 0.55,
}
AXIS = {
    "primary_frame": "frame", "stance": "stance",
    "E1_threat": "security_elements", "E2_referent": "security_elements",
    "E3_measures": "security_elements",
}


def _missing(v) -> bool:
    """Return whether a workbook cell is missing."""
    if v is None:
        return True
    s = str(v).strip()
    return s == "" or s.upper() == "NA"


def _read_coder(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)
    ws = wb.active
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    idx = {h: i for i, h in enumerate(header)}
    rows = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        doc_id = row[idx["doc_id"]]
        if doc_id is None:
            continue
        rows[doc_id] = {f: row[idx[f]] for f in FIELDS if f in idx}
    return rows


def _alpha(reliability_matrix, level):
    import krippendorff
    return krippendorff.alpha(reliability_data=reliability_matrix,
                              level_of_measurement=level)


def _encode(values):
    """Encode categories jointly while preserving missing values."""
    cats = sorted({str(v).strip() for v in values if not _missing(v)})
    code = {c: i for i, c in enumerate(cats)}
    out = [np.nan if _missing(v) else float(code[str(v).strip()]) for v in values]
    return out, code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Task 2 — Krippendorff IRR (codebook v0.2)")
    ap.add_argument("--coder-a", default="data/coding/pilot/pilot_sample_coder_A_v0.2.xlsx")
    ap.add_argument("--coder-b", default="data/coding/pilot/pilot_sample_coder_B_v0.2.xlsx")
    ap.add_argument("--out", default="data/reports/irr_report.json")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)

    run_id = C.gen_run_id()
    log = C.JsonLogger("data/logs/%s.log" % TASK, run_id, TASK)

    a = _read_coder(C.resolve(args.coder_a))
    b = _read_coder(C.resolve(args.coder_b))
    common_ids = sorted(set(a) & set(b))
    if not common_ids:
        raise SystemExit("No overlapping doc_ids between coders.")
    n_coded = sum(1 for d in common_ids
                  if not _missing(a[d].get("primary_frame")))
    if n_coded == 0:
        raise SystemExit("Workbooks appear empty — populate labels before running IRR.")
    log.info("loaded", n_units=len(common_ids), n_coded=n_coded)

    rng = np.random.default_rng(SEED)
    results = {}
    for field, level in FIELDS.items():
        va = [a[d].get(field) for d in common_ids]
        vb = [b[d].get(field) for d in common_ids]
        ca, _ = _encode([*va, *vb])
        n = len(common_ids)
        row_a, row_b = np.array(ca[:n]), np.array(ca[n:])
        matrix = np.array([row_a, row_b], dtype=float)
        n_pair = int(np.sum(~np.isnan(row_a) & ~np.isnan(row_b)))

        try:
            point = _alpha(matrix, level)
            if point is None or np.isnan(point):
                raise ValueError("nan alpha (single category or no pairable units)")
        except Exception as e:
            log.warn("alpha_failed", field=field, error=str(e))
            results[field] = {"axis": AXIS[field], "alpha": None, "ci95": [None, None],
                              "target": TARGETS[field], "meets_target": False,
                              "n_pairable": n_pair,
                              "note": "undefined (degenerate ratings — too few pairable units "
                                      "or a single category)"}
            continue

        boots = []
        for _ in range(args.n_boot):
            sel = rng.integers(0, n, size=n)
            m = matrix[:, sel]
            try:
                bv = _alpha(m, level)
                if bv is not None and not np.isnan(bv):
                    boots.append(bv)
            except Exception:
                pass
        if boots:
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo = hi = None
        results[field] = {
            "axis": AXIS[field],
            "alpha": round(float(point), 4),
            "ci95": [round(float(lo), 4) if lo is not None else None,
                     round(float(hi), 4) if hi is not None else None],
            "target": TARGETS[field],
            "meets_target": bool(point >= TARGETS[field]),
            "n_pairable": n_pair,
            "n_bootstrap": len(boots),
        }
        log.info("alpha", field=field, alpha=results[field]["alpha"],
                 ci95=results[field]["ci95"], n_pairable=n_pair,
                 meets=results[field]["meets_target"])

    frame = results.get("primary_frame", {})
    frame_alpha = frame.get("alpha")
    if frame_alpha is None:
        gate = "DEGENERATE"
        gate_msg = "frame-axis alpha undefined; revise structure / collect more coded units."
    elif frame_alpha >= TARGETS["primary_frame"]:
        gate = "LOCK"
        gate_msg = "frame axis meets target; v0.2 lockable, downstream H3 + LLM scaling proceed."
    elif frame_alpha >= 0.55:
        gate = "REVISE_AND_REPILOT"
        gate_msg = ("0.55 <= frame alpha < 0.67: sharpen §4/§7 discrimination on the worst "
                    "frame pairs, re-pilot on a 30-doc overlap sample before locking.")
    else:
        gate = "RESTRUCTURE"
        gate_msg = "frame alpha < 0.55: revise codebook structure (collapse/split frames); do not proceed."
    log.info("gate", decision=gate, frame_alpha=frame_alpha)

    report = {"run_id": run_id, "codebook_version": "v0.2",
              "n_units": len(common_ids), "n_boot": args.n_boot, "seed": SEED,
              "gate": {"decision": gate, "message": gate_msg}, "results": results}
    C.write_json_atomic(report, C.resolve(args.out))

    md = ["# Inter-coder Reliability (pilot, codebook v0.2)", "",
          f"- Units: {len(common_ids)}; bootstrap resamples: {args.n_boot} (seed {SEED})",
          f"- **Gate: {gate}** — {gate_msg}", "",
          "| axis | field | alpha | 95% CI | pairable n | target | meets? |",
          "|---|---|---:|---|---:|---:|:--:|"]
    for f, r in results.items():
        ci = f"[{r['ci95'][0]}, {r['ci95'][1]}]" if r["ci95"][0] is not None else "—"
        md.append(f"| {r['axis']} | {f} | {r['alpha']} | {ci} | {r['n_pairable']} | "
                  f"{r['target']} | {'yes' if r['meets_target'] else 'no'} |")
    md += ["",
           "Element fields (E1/E2/E3) are computed only over documents both coders coded "
           "`security`; `na`/`NA` sentinels are excluded as missing, so a small pairable n "
           "for the security elements is expected given the rarity of the security frame."]
    C.write_text_atomic("\n".join(md) + "\n",
                        str(C.resolve(args.out)).replace(".json", ".md"))
    print("IRR computed:", {f: results[f]["alpha"] for f in results}, "| gate:", gate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
