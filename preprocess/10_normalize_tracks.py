"""Build transformer, topic, and lexical text tracks."""
from __future__ import annotations

import pandas as pd

import DS518.preprocess.text_utils as text_utils
from DS518.preprocess.logging_utils import StepTimer

STEP = "10_normalize_tracks"
INTERIM_DIR = "track_normalized"


def run(df: pd.DataFrame, ctx):
    timer = StepTimer(STEP, ctx.logger)
    with timer:
        timer.input_count = len(df)
        tcfg = ctx.cfg.get("tracks", {})
        model = tcfg.get("spacy_model", "en_core_web_sm")
        batch_size = int(tcfg.get("spacy_batch_size", 1000))
        n_process = int(tcfg.get("spacy_n_process", 1))
        token_limit = int(tcfg.get("transformer_token_limit", 512))
        urltoken_repl = tcfg.get("topic", {}).get("urltoken_replacement", "urltoken")

        df = df.copy()
        is_comment = (df["document_type"] == "comment").tolist()

        # Comments use the no-quotes variant.
        base = df["document_text_clean_structural"].fillna("").astype(str)
        if "document_text_no_quotes" in df.columns:
            cm = df["document_type"] == "comment"
            base = base.copy()
            base.loc[cm] = df.loc[cm, "document_text_no_quotes"].fillna("").astype(str)
        transformer = [text_utils.make_transformer_text(t, is_comment=c, remove_quotes=False)
                       for t, c in zip(base.tolist(), is_comment)]
        df["text_transformer"] = transformer
        est = [text_utils.estimate_transformer_tokens(t) for t in transformer]
        df["transformer_token_count_estimate"] = est
        df["transformer_over_512_flag"] = [e > token_limit for e in est]

        nlp = text_utils.get_nlp(model)
        eng_sw = text_utils.english_stopwords(model)
        reddit_sw = text_utils.load_reddit_stopwords(str(ctx.paths["reddit_stopwords"]))

        # Topic and lexical tracks retain quoted text.
        source = df["document_text_clean_structural"].fillna("").astype(str).tolist()

        topic_out = [None] * len(source)
        lexical_out = [None] * len(source)
        topic_counts = [0] * len(source)
        lexical_counts = [0] * len(source)

        from tqdm import tqdm
        pipe = nlp.pipe(source, batch_size=batch_size, n_process=n_process)
        for i, doc in enumerate(tqdm(pipe, total=len(source), desc="  spaCy lemmatize",
                                     unit="doc", mininterval=2.0, dynamic_ncols=True)):
            tp = text_utils.normalize_topic_from_doc(doc, urltoken_replacement=urltoken_repl)
            lx = text_utils.normalize_lexical_from_doc(
                doc, eng_stopwords=eng_sw, reddit_stopwords=reddit_sw)
            topic_out[i] = tp
            lexical_out[i] = lx
            topic_counts[i] = len(tp.split()) if tp else 0
            lexical_counts[i] = len(lx.split()) if lx else 0

        df["text_topic"] = topic_out
        df["text_lexical"] = lexical_out
        df["text_topic_token_count"] = topic_counts
        df["text_lexical_token_count"] = lexical_counts

        timer.output_count = len(df)
        timer.dropped_count = 0
        n_empty_topic = int(sum(1 for t in topic_out if not t))
        n_empty_lex = int(sum(1 for t in lexical_out if not t))
        if n_empty_lex:
            timer.warn(f"{n_empty_lex} doc(s) have empty lexical track after "
                       "stopword removal (kept; transformer/topic still populated)")
        ctx.report_data["track_summary"] = {
            "empty_topic_tracks": n_empty_topic,
            "empty_lexical_tracks": n_empty_lex,
            "transformer_over_512": int(df["transformer_over_512_flag"].sum()),
        }
    return df, timer
