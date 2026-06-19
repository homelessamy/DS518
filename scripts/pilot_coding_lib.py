#!/usr/bin/env python3
"""Validation, workbook I/O, and constants for pilot coding."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

# Ordered by the codebook decision tree.
FRAMES = [
    "security", "energy_geopolitical", "scientific", "ethical_moral",
    "economic", "lifestyle_behavioural", "OFF_TOPIC", "NO_FRAME",
]
SUBSTANTIVE_FRAMES = FRAMES[:6]
NON_FRAMES = ["OFF_TOPIC", "NO_FRAME"]

STANCES = ["PRO_ACTION", "FATALIST", "NEUTRAL", "NA"]
SUBSTANTIVE_STANCES = ["PRO_ACTION", "FATALIST", "NEUTRAL"]

YES_NO = ["yes", "no"]
YES_NO_NA = ["yes", "no", "na"]
REFERENTS = ["R_STATE", "R_ENERGY", "R_PLANETARY", "R_CIVILISATIONAL", "R_ECONOMIC"]
REFERENTS_NA = REFERENTS + ["na"]

CONFIDENCE = ["high", "medium", "low"]
BOUNDARY_FLAGS = [
    "SECURITY_VS_ENERGY_GEOPOLITICAL", "SCIENTIFIC_VS_ECONOMIC",
    "ETHICAL_VS_LIFESTYLE", "ENGAGES_SECURITY_FRAME_BUT_REJECTS",
    "MULTI_FRAME_WITHIN_20PCT",
]
NOTES = ["DENIAL", "NON_ENGLISH_RESIDUAL", "QUOTED_NOT_ENDORSED", "IRONY_SUSPECTED", "FRAGMENT"]

ELEMENT_FIELDS = ("E1_threat", "E2_referent", "E3_measures")
LABEL_COLS = (
    "primary_frame", "stance", "E1_threat", "E2_referent", "E3_measures",
    "confidence", "boundary_flag", "rationale", "notes",
)

DECISION_ORDER = (
    "Apply in order; STOP at first match (codebook §3):\n"
    "1) On-topic (climate / energy / environment / geopolitical-energy nexus)? "
    "If no -> OFF_TOPIC.\n"
    "2) Existential threat to a referent AND extraordinary measures? -> security.\n"
    "3) Energy production/supply/geopolitics/independence (not existential)? -> energy_geopolitical.\n"
    "4) Scientific evidence / models / mechanisms / projections? -> scientific.\n"
    "5) Moral obligation / justice / rights / duties / intergenerational? -> ethical_moral.\n"
    "6) Costs / prices / jobs / markets / carbon pricing as instrument? -> economic.\n"
    "7) Personal/community practice, consumption, behaviour, lifestyle? -> lifestyle_behavioural.\n"
    "8) On-topic but none of the above -> NO_FRAME."
)
STANCE_HELP = {
    "PRO_ACTION": "Orients toward action being possible/necessary/worthwhile (incl. angry urgency to do more).",
    "FATALIST": "Orients toward action being futile / too late / inevitable warming / locked-in.",
    "NEUTRAL": "On-topic, substantively framed, but no evaluative orientation toward action.",
    "NA": "Set automatically for OFF_TOPIC / NO_FRAME.",
}
ELEMENT_HELP = {
    "E1_threat": "Existential-threat framing (survival/collapse/catastrophe/irreversibility). "
                 "Almost always 'yes' in a security doc; 'no' is the rare referent+measures case.",
    "E2_referent": "The thing existentially threatened (most central one). NONE is not available.",
    "E3_measures": "Extraordinary measures bypassing normal politics: wartime mobilisation, "
                   "emergency declaration, nationalisation, sanctions/embargo, suspending review, rationing.",
}
REFERENT_HELP = {
    "R_STATE": "A state/nation, sovereignty, territorial integrity, the polity.",
    "R_ENERGY": "Energy supply, the grid, energy sovereignty.",
    "R_PLANETARY": "The planet, biosphere, climate system itself.",
    "R_CIVILISATIONAL": "Civilisation, society, 'our way of life'.",
    "R_ECONOMIC": "The economy / material order as a survival-level referent.",
}


@dataclass
class CodingDoc:
    row: int
    doc_id: str
    text: str
    primary_frame: str | None = None
    stance: str | None = None
    E1_threat: str | None = None
    E2_referent: str | None = None
    E3_measures: str | None = None
    confidence: str | None = None
    boundary_flag: str | None = None
    rationale: str | None = None
    notes: str | None = None

    @property
    def is_coded(self) -> bool:
        return _norm(self.primary_frame) is not None


def _norm(v) -> str | None:
    """Normalise a cell value to a non-empty stripped string or None."""
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _is_na(v) -> bool:
    """Return whether a value is the NA sentinel."""
    s = _norm(v)
    return s is not None and s.upper() == "NA"


def validate(primary_frame, stance=None, E1_threat=None, E2_referent=None,
             E3_measures=None, confidence=None, boundary_flag=None, notes=None):
    """Normalize a label set and enforce the codebook binding rules."""
    warnings: list[str] = []
    pf = _norm(primary_frame)
    if pf is None:
        raise ValueError("primary_frame is required.")
    if pf not in FRAMES:
        raise ValueError(f"primary_frame {pf!r} not in {FRAMES}")

    st = _norm(stance)
    e1, e2, e3 = _norm(E1_threat), _norm(E2_referent), _norm(E3_measures)
    conf = _norm(confidence)
    bf = _norm(boundary_flag)
    nt = _norm(notes)

    if pf in NON_FRAMES:
        if st is not None and not _is_na(st):
            raise ValueError(f"stance must be NA for {pf} (set automatically).")
        st = "NA"
    else:
        if st is None:
            warnings.append("stance not set (required for a substantive frame).")
        elif _is_na(st):
            raise ValueError("stance NA is only valid for OFF_TOPIC / NO_FRAME.")
        elif st not in SUBSTANTIVE_STANCES:
            raise ValueError(f"stance {st!r} not in {SUBSTANTIVE_STANCES}")

    if pf == "security":
        if e1 is not None and not _is_na(e1) and e1 not in YES_NO:
            raise ValueError(f"E1_threat {e1!r} not in {YES_NO}")
        if e2 is not None and not _is_na(e2) and e2 not in REFERENTS:
            extra = " (NONE removed in v0.2 §6)" if e2.upper() == "NONE" else ""
            raise ValueError(f"E2_referent {e2!r} not in {REFERENTS}{extra}")
        if e3 is not None and not _is_na(e3) and e3 not in YES_NO:
            raise ValueError(f"E3_measures {e3!r} not in {YES_NO}")
        for name, val in (("E1_threat", e1), ("E2_referent", e2), ("E3_measures", e3)):
            if val is None or _is_na(val):
                warnings.append(f"{name} not set (expected for security).")
        e1 = None if _is_na(e1) else e1
        e2 = None if _is_na(e2) else e2
        e3 = None if _is_na(e3) else e3
    else:
        for name, val in (("E1_threat", e1), ("E2_referent", e2), ("E3_measures", e3)):
            if val is not None and not _is_na(val):
                raise ValueError(
                    f"{name} must be na for {pf} (elements are coded only for security)."
                )
        e1 = e2 = e3 = "na"

    if conf is not None and conf not in CONFIDENCE:
        raise ValueError(f"confidence {conf!r} not in {CONFIDENCE}")
    if conf is None:
        warnings.append("confidence not set (expected high/medium/low).")
    if bf is not None and bf not in BOUNDARY_FLAGS:
        raise ValueError(f"boundary_flag {bf!r} not in {BOUNDARY_FLAGS}")
    if nt is not None and nt not in NOTES:
        raise ValueError(f"notes {nt!r} not in {NOTES}")

    clean = {
        "primary_frame": pf, "stance": st,
        "E1_threat": e1, "E2_referent": e2, "E3_measures": e3,
        "confidence": conf, "boundary_flag": bf, "notes": nt,
    }
    return clean, warnings


def _col_index(ws) -> dict[str, int]:
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    return {h: i + 1 for i, h in enumerate(header) if h is not None}


def load_docs(workbook_path: str | os.PathLike) -> list[CodingDoc]:
    """Read coding rows, including any labels already saved."""
    path = Path(workbook_path)
    wb = load_workbook(path, data_only=True)
    ws = wb.active
    idx = _col_index(ws)
    required = {"doc_id", "text_transformer"}
    missing = required - set(idx)
    if missing:
        raise ValueError(f"workbook missing columns: {missing}")
    docs: list[CodingDoc] = []
    for r, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        did = row[idx["doc_id"] - 1]
        if did is None:
            continue
        docs.append(CodingDoc(
            row=r,
            doc_id=str(did),
            text="" if row[idx["text_transformer"] - 1] is None
                 else str(row[idx["text_transformer"] - 1]),
            primary_frame=_get(row, idx, "primary_frame"),
            stance=_get(row, idx, "stance"),
            E1_threat=_get(row, idx, "E1_threat"),
            E2_referent=_get(row, idx, "E2_referent"),
            E3_measures=_get(row, idx, "E3_measures"),
            confidence=_get(row, idx, "confidence"),
            boundary_flag=_get(row, idx, "boundary_flag"),
            rationale=_get(row, idx, "rationale"),
            notes=_get(row, idx, "notes"),
        ))
    return docs


def _get(row, idx, col):
    return _norm(row[idx[col] - 1]) if col in idx else None


def save_label(workbook_path: str | os.PathLike, doc_id: str, primary_frame,
               stance=None, E1_threat=None, E2_referent=None, E3_measures=None,
               confidence=None, boundary_flag=None, rationale=None, notes=None):
    """Validate and atomically save one document's labels."""
    clean, warnings = validate(primary_frame, stance, E1_threat, E2_referent,
                               E3_measures, confidence, boundary_flag, notes)
    clean["rationale"] = _norm(rationale)

    path = Path(workbook_path)
    wb = load_workbook(path)
    ws = wb.active
    idx = _col_index(ws)
    for col in LABEL_COLS:
        if col not in idx:
            raise ValueError(f"workbook missing label column {col!r}")

    target_row = None
    for r, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        if str(row[idx["doc_id"] - 1]) == str(doc_id):
            target_row = r
            break
    if target_row is None:
        raise ValueError(f"doc_id {doc_id!r} not found in workbook")

    for col in LABEL_COLS:
        ws.cell(row=target_row, column=idx[col]).value = clean.get(col)

    tmp = path.with_suffix(path.suffix + ".tmp")
    wb.save(tmp)
    os.replace(tmp, path)
    return warnings


def progress(workbook_path: str | os.PathLike) -> dict:
    docs = load_docs(workbook_path)
    coded = [d for d in docs if d.is_coded]
    frames: dict[str, int] = {}
    stances: dict[str, int] = {}
    for d in coded:
        frames[d.primary_frame] = frames.get(d.primary_frame, 0) + 1
        s = d.stance or "—"
        stances[s] = stances.get(s, 0) + 1
    return {"total": len(docs), "coded": len(coded),
            "remaining": len(docs) - len(coded),
            "frame_counts": frames, "stance_counts": stances}


def first_uncoded_index(docs: list[CodingDoc]) -> int:
    for i, d in enumerate(docs):
        if not d.is_coded:
            return i
    return len(docs)


def build_workbook_bytes(rows: list[dict]) -> bytes:
    """Build a blank coder workbook with validation dropdowns."""
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "pilot_coding"
    headers = ["doc_id", "text_transformer", *LABEL_COLS]
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([r["doc_id"], r["text_transformer"]] + [""] * len(LABEL_COLS))

    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 90
    col_for = {name: get_column_letter(3 + i) for i, name in enumerate(LABEL_COLS)}
    for name, letter in col_for.items():
        ws.column_dimensions[letter].width = 40 if name == "rationale" else 22
    wrap = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        row[0].alignment = wrap

    n = len(rows) + 1

    def add_dv(field, options):
        dv = DataValidation(type="list", formula1='"%s"' % ",".join(options),
                            allow_blank=True, showDropDown=False)
        ws.add_data_validation(dv)
        letter = col_for[field]
        dv.add(f"{letter}2:{letter}{n}")

    add_dv("primary_frame", FRAMES)
    add_dv("stance", STANCES)
    add_dv("E1_threat", YES_NO_NA)
    add_dv("E2_referent", REFERENTS_NA)
    add_dv("E3_measures", YES_NO_NA)
    add_dv("confidence", CONFIDENCE)
    add_dv("boundary_flag", BOUNDARY_FLAGS)
    add_dv("notes", NOTES)

    ws.freeze_panes = "A2"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def mint_blank_workbooks(sample_path, out_dir, names, force=False) -> str:
    """Create blank workbooks from the frozen pilot sample and return their hash."""
    import hashlib
    import pyarrow.parquet as pq

    sample_path = Path(sample_path)
    out_dir = Path(out_dir)
    tbl = pq.read_table(sample_path, columns=["doc_id", "text_transformer", "stratum_id"])
    recs = list(zip(tbl.column("doc_id").to_pylist(),
                    tbl.column("text_transformer").to_pylist(),
                    tbl.column("stratum_id").to_pylist()))
    recs.sort(key=lambda t: (t[2], t[0]))
    rows = [{"doc_id": d, "text_transformer": t or ""} for d, t, _ in recs]
    wb_bytes = build_workbook_bytes(rows)

    for name in names:
        path = out_dir / name
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists; pass force=True to overwrite.")
        tmp = path.with_suffix(".xlsx.tmp")
        with open(tmp, "wb") as fh:
            fh.write(wb_bytes)
        os.replace(tmp, path)
    return hashlib.sha256(wb_bytes).hexdigest()


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="pilot coding helpers (v0.2)")
    sub = ap.add_subparsers(dest="cmd")

    m = sub.add_parser("mint-workbooks",
                       help="mint blank v0.2 coder workbooks from an existing pilot sample")
    m.add_argument("--sample", default="data/coding/pilot/pilot_sample.parquet")
    m.add_argument("--output-dir", default="data/coding/pilot")
    m.add_argument("--names", nargs="+",
                   default=["pilot_sample_coder_A_v0.2.xlsx", "pilot_sample_coder_B_v0.2.xlsx"])
    m.add_argument("--force", action="store_true")

    p = sub.add_parser("progress", help="print coding progress for a workbook")
    p.add_argument("workbook")

    args = ap.parse_args(argv)
    if args.cmd == "mint-workbooks":
        sha = mint_blank_workbooks(args.sample, args.output_dir, args.names, force=args.force)
        print(f"minted {len(args.names)} v0.2 workbook(s) in {args.output_dir} "
              f"(byte-identical, sha256 {sha[:12]}…): {', '.join(args.names)}")
    elif args.cmd == "progress":
        print(progress(args.workbook))
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
