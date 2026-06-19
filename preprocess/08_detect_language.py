"""Detect language and remove non-English or failed records."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.schemas as schemas
from DS518.preprocess.logging_utils import StepTimer

STEP = "08_detect_language"
INTERIM_DIR = "language_filtered"


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        lcfg = ctx.cfg.get("language", {})
        keep_langs = set(lcfg.get("keep_languages", ["en"]))
        min_chars = int(lcfg.get("min_chars_for_detection", 20))
        drop_too_short = bool(lcfg.get("drop_too_short", False))

        from langdetect import detect_langs, DetectorFactory
        from langdetect.lang_detect_exception import LangDetectException
        DetectorFactory.seed = int(ctx.cfg.get("langdetect_seed", 0))

        df = df.copy()
        texts = df["document_text_clean_structural"].fillna("").astype(str).tolist()

        langs = []
        confs = []
        statuses = []  # 'ok' | 'too_short' | 'error'
        from tqdm import tqdm
        for t in tqdm(texts, desc="  langdetect", unit="doc", mininterval=2.0,
                      dynamic_ncols=True):
            stripped = t.strip()
            if len(stripped) < min_chars:
                langs.append(None)
                confs.append(None)
                statuses.append("too_short")
                continue
            try:
                results = detect_langs(stripped)
                top = results[0]
                langs.append(top.lang)
                confs.append(round(float(top.prob), 4))
                statuses.append("ok")
            except LangDetectException:
                langs.append(None)
                confs.append(None)
                statuses.append("error")

        df["detected_language"] = langs
        df["language_confidence"] = confs
        df["_lang_status"] = statuses

        ok = df["_lang_status"] == "ok"
        too_short = df["_lang_status"] == "too_short"
        err = df["_lang_status"] == "error"

        if err.any():
            ctx.drop_logger.log_many_from_frame(
                df[err], step=STEP, reason_code=schemas.LANGUAGE_DETECTION_ERROR,
                message="langdetect raised on cleaned text")
            timer.drop_reasons[schemas.LANGUAGE_DETECTION_ERROR] = int(err.sum())

        non_en = ok & ~df["detected_language"].isin(keep_langs)
        if non_en.any():
            ctx.drop_logger.log_many_from_frame(
                df[non_en], step=STEP, reason_code=schemas.NON_ENGLISH,
                message="detected language not in keep list")
            timer.drop_reasons[schemas.NON_ENGLISH] = int(non_en.sum())

        if drop_too_short and too_short.any():
            ctx.drop_logger.log_many_from_frame(
                df[too_short], step=STEP, reason_code=schemas.LANGUAGE_TOO_SHORT,
                message=f"fewer than {min_chars} chars for reliable detection")
            timer.drop_reasons[schemas.LANGUAGE_TOO_SHORT] = int(too_short.sum())
            keep_mask = ok & df["detected_language"].isin(keep_langs)
        else:
            keep_mask = (ok & df["detected_language"].isin(keep_langs)) | too_short

        out = df[keep_mask].drop(columns=["_lang_status"]).copy()

        dist = df.loc[ok, "detected_language"].value_counts().to_dict()
        ctx.report_data["language_distribution"] = {str(k): int(v) for k, v in dist.items()}
        ctx.report_data["language_summary"] = {
            "detected_ok": int(ok.sum()),
            "too_short": int(too_short.sum()),
            "errors": int(err.sum()),
            "non_english_dropped": int(non_en.sum()),
            "confidence_available": True,
        }

        timer.output_count = len(out)
        timer.dropped_count = timer.input_count - timer.output_count
    return out, timer
