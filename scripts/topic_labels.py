#!/usr/bin/env python3
"""Build and validate STM topic-label review sheets."""
from __future__ import annotations

import csv
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402
import DS518.scripts.pilot_coding_lib as L  # noqa: E402

YES_NO = ["yes", "no"]
TOPIC_FRAMES = list(L.SUBSTANTIVE_FRAMES) + ["NO_FRAME"]
TOPIC_LABEL_COLS = ("climate_relevant", "frame", "frame_confidence", "topic_notes")
K_BY_DT = {"posts": 70, "comments": 30}
DEFAULT_N_EXEMPLARS = 5
SNIPPET_CHARS = 320


def _norm(v):
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def validate(climate_relevant, frame=None, frame_confidence=None):
    """Normalize a topic label and apply its frame constraints."""
    warnings: list[str] = []
    cr = _norm(climate_relevant)
    if cr is None:
        raise ValueError("climate_relevant is required (yes/no).")
    if cr not in YES_NO:
        raise ValueError(f"climate_relevant {cr!r} not in {YES_NO}")
    fr = _norm(frame)
    fc = _norm(frame_confidence)

    if cr == "no":
        if fr is not None and fr != "NO_FRAME":
            raise ValueError(f"frame must be NO_FRAME (or blank) when climate_relevant=no, got {fr!r}")
        fr = "NO_FRAME"
    else:
        if fr is None:
            warnings.append("frame not set (required for a climate-relevant topic).")
        elif fr not in TOPIC_FRAMES:
            raise ValueError(f"frame {fr!r} not in {TOPIC_FRAMES}")

    if fc is not None and fc not in L.CONFIDENCE:
        raise ValueError(f"frame_confidence {fc!r} not in {L.CONFIDENCE}")
    if fc is None:
        warnings.append("frame_confidence not set.")
    return {"climate_relevant": cr, "frame": fr, "frame_confidence": fc}, warnings


def _read_topic_terms(dt_dir: Path) -> dict[int, dict]:
    """topic -> {prob_terms, frex_terms} from topic_terms.csv."""
    out: dict[int, dict] = {}
    with open(dt_dir / "topic_terms.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            out[int(row["topic"])] = {"prob_terms": row.get("prob_terms", ""),
                                      "frex_terms": row.get("frex_terms", "")}
    return out


def _read_provisional(dt_dir: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    p = dt_dir / "topic_labels_provisional.csv"
    if not p.exists():
        return out
    with open(p, newline="") as fh:
        for row in csv.DictReader(fh):
            out[int(row["topic"])] = row.get("provisional_label", "")
    return out


def _topic_stats_and_exemplars(dt_dir: Path, K: int, n_ex: int):
    """Compute topic prevalence and highest-weight exemplar documents."""
    import numpy as np
    import pyarrow.parquet as pq

    cols = ["doc_id", "subreddit", "window"] + [f"topic_{k}" for k in range(1, K + 1)]
    tbl = pq.read_table(dt_dir / "topic_proportions.parquet", columns=cols)
    doc_ids = tbl.column("doc_id").to_pylist()
    subs = tbl.column("subreddit").to_pylist()
    wins = tbl.column("window").to_pylist()
    theta = np.column_stack([tbl.column(f"topic_{k}").to_numpy(zero_copy_only=False)
                             for k in range(1, K + 1)]).astype("float64")
    n = theta.shape[0]
    prevalence = theta.mean(axis=0)
    dominant = theta.argmax(axis=1)
    dom_count = np.bincount(dominant, minlength=K)
    exemplars: dict[int, list] = {}
    for k in range(K):
        top = np.argpartition(theta[:, k], -n_ex)[-n_ex:]
        top = top[np.argsort(theta[top, k])[::-1]]
        exemplars[k + 1] = [(doc_ids[i], float(theta[i, k]), subs[i], wins[i]) for i in top]
    return prevalence, dom_count, (dom_count / n), exemplars, n


def _load_exemplar_text(doc_ids: set[str]) -> dict[str, str]:
    import pyarrow.compute as pc
    ds = C.load_dataset("data/processed/text_transformer")
    tbl = ds.to_table(columns=["id", "text_transformer"],
                      filter=pc.field("id").isin(list(doc_ids)))
    return dict(zip(tbl.column("id").to_pylist(),
                    tbl.column("text_transformer").to_pylist()))


def build_sheet(document_type: str, n_exemplars: int, out_dir: Path, force: bool) -> Path:
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.styles import Alignment, Font

    K = K_BY_DT[document_type]
    dt_dir = C.resolve(f"data/models/stm/{document_type}")
    terms = _read_topic_terms(dt_dir)
    prov = _read_provisional(dt_dir)
    prevalence, dom_count, dom_pct, exemplars, n_docs = _topic_stats_and_exemplars(
        dt_dir, K, n_exemplars)

    need_ids = {e[0] for ex in exemplars.values() for e in ex}
    text_map = _load_exemplar_text(need_ids)

    wb = Workbook()
    ws = wb.active
    ws.title = f"topics_{document_type}"
    ex_headers = [f"exemplar_{i+1}" for i in range(n_exemplars)]
    headers = (["topic", "provisional_label", "prevalence", "dominant_docs", "dominant_pct",
                "prob_terms", "frex_terms"] + ex_headers + list(TOPIC_LABEL_COLS))
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True)
    col = {h: i + 1 for i, h in enumerate(headers)}

    for t in range(1, K + 1):
        ex_cells = []
        for (did, th, sub, win) in exemplars[t]:
            txt = (text_map.get(did, "") or "")[:SNIPPET_CHARS]
            ex_cells.append(f"[θ={th:.3f} · r/{sub} · {win}] {txt}")
        ex_cells += [""] * (n_exemplars - len(ex_cells))
        row = ([t, prov.get(t, ""), round(float(prevalence[t-1]), 5),
                int(dom_count[t-1]), round(float(dom_pct[t-1]) * 100, 2),
                terms.get(t, {}).get("prob_terms", ""),
                terms.get(t, {}).get("frex_terms", "")]
               + ex_cells + ["", "", "", ""])
        ws.append(row)

    ws.column_dimensions[get_column_letter(col["topic"])].width = 6
    ws.column_dimensions[get_column_letter(col["provisional_label"])].width = 28
    for h in ("prob_terms", "frex_terms"):
        ws.column_dimensions[get_column_letter(col[h])].width = 46
    for h in ex_headers:
        ws.column_dimensions[get_column_letter(col[h])].width = 70
    for h in TOPIC_LABEL_COLS:
        ws.column_dimensions[get_column_letter(col[h])].width = 18
    wrap = Alignment(wrap_text=True, vertical="top")
    for r in ws.iter_rows(min_row=2):
        for cell in r:
            cell.alignment = wrap

    n = K + 1

    def add_dv(h, options):
        dv = DataValidation(type="list", formula1='"%s"' % ",".join(options),
                            allow_blank=True, showDropDown=False)
        ws.add_data_validation(dv)
        letter = get_column_letter(col[h])
        dv.add(f"{letter}2:{letter}{n}")

    add_dv("climate_relevant", YES_NO)
    add_dv("frame", TOPIC_FRAMES)
    add_dv("frame_confidence", L.CONFIDENCE)

    ws.freeze_panes = "B2"
    out_path = out_dir / f"topic_label_sheet_{document_type}.xlsx"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} exists; pass --force to overwrite.")
    buf = io.BytesIO()
    wb.save(buf)
    tmp = out_path.with_suffix(".xlsx.tmp")
    with open(tmp, "wb") as fh:
        fh.write(buf.getvalue())
    os.replace(tmp, out_path)
    return out_path


def load_labels(path: str | os.PathLike) -> list[dict]:
    """Read and validate a completed topic-label sheet."""
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)
    ws = wb.active
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    idx = {h: i for i, h in enumerate(header)}
    out = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[idx["topic"]] is None:
            continue
        clean, warns = validate(row[idx["climate_relevant"]], row[idx["frame"]],
                                row[idx["frame_confidence"]])
        clean["topic"] = int(row[idx["topic"]])
        clean["topic_notes"] = _norm(row[idx["topic_notes"]]) if "topic_notes" in idx else None
        clean["warnings"] = warns
        out.append(clean)
    return out


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="STM topic-labelling sheet (codebook v0.2)")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build", help="build topic-label review workbook(s)")
    b.add_argument("--document-type", choices=["posts", "comments", "both"], default="both")
    b.add_argument("--n-exemplars", type=int, default=DEFAULT_N_EXEMPLARS)
    b.add_argument("--output-dir", default="data/coding/topics")
    b.add_argument("--force", action="store_true")
    p = sub.add_parser("progress", help="summarise a completed topic-label sheet")
    p.add_argument("sheet")

    args = ap.parse_args(argv)
    if args.cmd == "build":
        out_dir = C.resolve(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dts = ["posts", "comments"] if args.document_type == "both" else [args.document_type]
        for dt in dts:
            path = build_sheet(dt, args.n_exemplars, out_dir, args.force)
            print(f"built {dt} topic sheet ({K_BY_DT[dt]} topics, {args.n_exemplars} exemplars each): {path}")
    elif args.cmd == "progress":
        rows = load_labels(args.sheet)
        coded = [r for r in rows if r["climate_relevant"] is not None]
        rel = [r for r in coded if r["climate_relevant"] == "yes"]
        frames: dict = {}
        for r in rel:
            frames[r["frame"]] = frames.get(r["frame"], 0) + 1
        print(f"{len(coded)}/{len(rows)} topics labelled · climate_relevant=yes: {len(rel)} · frames: {frames}")
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
