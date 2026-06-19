#!/usr/bin/env python3
"""Score panel documents with the CardiffNLP RoBERTa sentiment model."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
CLIMATE_SUBREDDITS = ["climate", "climatechange", "environment", "sustainability"]
TASK = "h2_sentiment"


def pick_device(requested: str | None) -> str:
    import torch
    if requested:
        return requested
    if not torch.cuda.is_available():
        return "cpu"
    best, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best, best_free = i, free
    return f"cuda:{best}"


def main(argv=None) -> int:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser(description="H2 RoBERTa sentiment scoring")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default="data/processed/sentiment_scores")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    run_id = C.gen_run_id()
    started = C.utc_now_iso()
    log = C.JsonLogger("data/logs/%s.log" % TASK, run_id, TASK)
    out_dir = C.resolve(args.output_dir)
    out_path = out_dir / "sentiment_scores.parquet"
    if out_path.exists() and not args.force:
        raise FileExistsError(f"{out_path} exists; pass --force.")

    fs = pq.read_table("data/processed/frames/frame_scores.parquet",
                       columns=["doc_id", "document_type", "subreddit", "created_utc", "time_index"],
                       filters=[("subreddit", "in", CLIMATE_SUBREDDITS)])
    keys = {r["doc_id"]: r for r in fs.to_pylist()}
    want = set(keys)
    log.info("panel", n=len(want), subreddits=CLIMATE_SUBREDDITS)

    ds = C.load_dataset("data/processed/text_transformer")
    id2text: dict[str, str] = {}
    for batch in ds.scanner(columns=["id", "text_transformer"], batch_size=50000).to_batches():
        ids = batch.column("id").to_pylist()
        txt = batch.column("text_transformer").to_pylist()
        for i, t in zip(ids, txt):
            if i in want:
                id2text[i] = t or ""
    missing = len(want) - len(id2text)
    if missing:
        log.warn("text_missing", n=missing)
    doc_ids = [i for i in keys if i in id2text]
    log.info("text_loaded", n=len(doc_ids), missing=missing)

    device = pick_device(args.device)
    log.info("device", device=device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval().to(device)
    use_fp16 = device.startswith("cuda")
    if use_fp16:
        model.half()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    order = [id2label[i] for i in range(len(id2label))]
    neg_i = order.index("negative") if "negative" in order else 0
    pos_i = order.index("positive") if "positive" in order else len(order) - 1

    probs = np.zeros((len(doc_ids), 3), dtype="float32")
    bs = args.batch_size
    n = len(doc_ids)
    with torch.no_grad():
        for s in range(0, n, bs):
            chunk = doc_ids[s:s + bs]
            enc = tok([id2text[i] for i in chunk], padding=True, truncation=True,
                      max_length=args.max_length, return_tensors="pt").to(device)
            logits = model(**enc).logits.float()
            p = torch.softmax(logits, dim=-1).cpu().numpy()
            probs[s:s + len(chunk)] = p
            if (s // bs) % 200 == 0:
                log.info("progress", done=s, total=n)
    log.info("scored", n=n)

    polarity = probs[:, pos_i] - probs[:, neg_i]
    label_idx = probs.argmax(axis=1)
    labels = np.array(order)[label_idx]

    cols = {
        "doc_id": pa.array(doc_ids, pa.string()),
        "document_type": pa.array([keys[i]["document_type"] for i in doc_ids], pa.string()),
        "subreddit": pa.array([keys[i]["subreddit"] for i in doc_ids], pa.string()),
        "created_utc": pa.array([keys[i]["created_utc"] for i in doc_ids], pa.int64()),
        "time_index": pa.array([keys[i]["time_index"] for i in doc_ids], pa.int8()),
        "p_negative": pa.array(probs[:, neg_i], pa.float32()),
        "p_neutral": pa.array(probs[:, order.index("neutral")] if "neutral" in order
                              else np.zeros(n, "float32"), pa.float32()),
        "p_positive": pa.array(probs[:, pos_i], pa.float32()),
        "polarity": pa.array(polarity, pa.float32()),
        "sentiment_label": pa.array(labels, pa.string()),
    }
    C.write_parquet_atomic(pa.table(cols), out_path)

    diag = {"run_id": run_id, "model": args.model, "device": device, "n_scored": n,
            "n_missing_text": missing, "label_order": order,
            "mean_polarity": float(polarity.mean()),
            "label_distribution": {l: int((labels == l).sum()) for l in order},
            "max_length": args.max_length, "batch_size": bs}
    C.write_json_atomic(diag, out_dir / "sentiment_diagnostic.json")
    finished = C.utc_now_iso()
    C.write_manifest("h2_sentiment", run_id, "config/stm.yaml", started, finished,
                     input_counts={"panel_docs": len(want)}, output_counts={"scored": n},
                     parameter_dump={"model": args.model, "max_length": args.max_length,
                                     "subreddits": CLIMATE_SUBREDDITS}, extra={"diagnostic": diag})
    print(f"sentiment scored: {n} docs ({device}); mean polarity {polarity.mean():.4f}; "
          f"labels {diag['label_distribution']}; -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
