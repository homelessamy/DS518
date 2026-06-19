"""Cleaning and normalization for transformer, topic, and lexical text."""
from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

URL_RE = re.compile(r"""(?xi)
    \b(
        (?:https?://|www\.)
        [^\s<>()\[\]"']*          # url body
        [^\s<>()\[\]"'.,!?;:]     # last char is not trailing punctuation
        |
        (?:https?://|www\.)       # degenerate single-token url
    )
""")

MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")

MD_BOLD_ITALIC_RE = re.compile(r"(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
MD_STRIKETHROUGH_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
MD_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
MD_BULLET_RE = re.compile(r"^\s{0,3}[-*+]\s+", re.MULTILINE)
MD_NUMLIST_RE = re.compile(r"^\s{0,3}\d+\.\s+", re.MULTILINE)
MD_HR_RE = re.compile(r"^\s{0,3}([-*_])\1{2,}\s*$", re.MULTILINE)

BLOCKQUOTE_LINE_RE = re.compile(r"^\s*>+\s?.*$", re.MULTILINE)
HAS_BLOCKQUOTE_RE = re.compile(r"^\s*>+", re.MULTILINE)

EDIT_MARKER_RE = re.compile(
    r"(?im)^\s*(edit\s*\d*\s*[:\-]|edited\s*[:\-]?|update\s*\d*\s*[:\-]|"
    r"eta\s*[:\-]|tl;?dr\s*[:\-])"
)

HAS_MARKDOWN_RE = re.compile(r"(\*{1,3}\S|_{1,3}\S|~~|`|^\s{0,3}#{1,6}\s|"
                             r"^\s{0,3}[-*+]\s|\]\()", re.MULTILINE)

WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+", re.UNICODE)

DELETED_REMOVED = {"[deleted]", "[removed]"}

URL_TOKEN = "URL_TOKEN"


def is_deleted_removed(text: Optional[str]) -> bool:
    if text is None:
        return False
    return text.strip().lower() in {"[deleted]", "[removed]"}


def is_blank(text: Optional[str]) -> bool:
    return text is None or text.strip() == ""


def contains_url(text: str) -> bool:
    return bool(URL_RE.search(text)) or bool(MD_LINK_RE.search(text))


def contains_markdown(text: str) -> bool:
    return bool(HAS_MARKDOWN_RE.search(text))


def contains_blockquote(text: str) -> bool:
    return bool(HAS_BLOCKQUOTE_RE.search(text))


def contains_edit_marker(text: str) -> bool:
    return bool(EDIT_MARKER_RE.search(text))


def word_tokens(text: Optional[str]) -> list[str]:
    if not text:
        return []
    return WORD_RE.findall(text)


def token_count(text: Optional[str]) -> int:
    return len(word_tokens(text))


def decode_entities(text: str) -> str:
    """Decode nested HTML entities and normalize Unicode."""
    prev = None
    out = text
    for _ in range(3):
        if out == prev:
            break
        prev = out
        out = html.unescape(out)
    out = unicodedata.normalize("NFKC", out)
    return out


def replace_urls(text: str, url_token: str = URL_TOKEN) -> str:
    text = MD_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub(url_token, text)
    return text


def strip_markdown(text: str) -> str:
    text = MD_CODE_FENCE_RE.sub(" ", text)
    text = MD_INLINE_CODE_RE.sub(r"\1", text)
    text = MD_BOLD_ITALIC_RE.sub(r"\2", text)
    text = MD_STRIKETHROUGH_RE.sub(r"\1", text)
    text = MD_HEADING_RE.sub("", text)
    text = MD_HR_RE.sub(" ", text)
    text = MD_BULLET_RE.sub("", text)
    text = MD_NUMLIST_RE.sub("", text)
    return text


def normalize_whitespace(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def remove_blockquotes(text: str) -> str:
    """Drop lines beginning with '>' (Reddit blockquotes)."""
    kept = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]
    return "\n".join(kept)


def clean_structural(text: str, *, url_token: str = URL_TOKEN,
                     do_strip_markdown: bool = True) -> str:
    """Clean structure while preserving casing, punctuation, and emoji."""
    if text is None:
        return ""
    out = decode_entities(text)
    out = replace_urls(out, url_token)
    if do_strip_markdown:
        out = strip_markdown(out)
    out = normalize_whitespace(out)
    return out


@lru_cache(maxsize=4)
def load_reddit_stopwords(path: str) -> frozenset:
    words = set()
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                words.add(line.lower())
    return frozenset(words)


_NLP = None
_NLP_STOPWORDS: frozenset = frozenset()


def get_nlp(model: str = "en_core_web_sm"):
    """Load and cache the spaCy pipeline with only what lemmatization needs."""
    global _NLP, _NLP_STOPWORDS
    if _NLP is None:
        import spacy
        _NLP = spacy.load(model, disable=["parser", "ner"])
        _NLP.max_length = 2_000_000
        from spacy.lang.en.stop_words import STOP_WORDS
        _NLP_STOPWORDS = frozenset(w.lower() for w in STOP_WORDS)
    return _NLP


def english_stopwords(model: str = "en_core_web_sm") -> frozenset:
    get_nlp(model)
    return _NLP_STOPWORDS


def make_transformer_text(clean_structural_text: str, *, is_comment: bool,
                          remove_quotes: bool = True) -> str:
    """Transformer track: preserve casing/punct/emoji; strip comment blockquotes."""
    text = clean_structural_text or ""
    if is_comment and remove_quotes:
        text = remove_blockquotes(text)
    return normalize_whitespace(text)


_TOPIC_KEEP_RE = re.compile(r"[^a-z0-9'\s]")
_LEX_KEEP_RE = re.compile(r"[^a-z\s]")


def _lemmas_from_doc(doc) -> list[str]:
    return [t.lemma_.lower().strip() for t in doc
            if not t.is_space and t.lemma_.strip()]


def normalize_topic_from_doc(doc, *, urltoken_replacement: str = "urltoken") -> str:
    """Build topic text from an already-parsed spaCy document."""
    lemmas = _lemmas_from_doc(doc)
    out = []
    url_lemma = "url_token"
    for lem in lemmas:
        if lem in (url_lemma, "url token"):
            out.append(urltoken_replacement)
            continue
        lem = _TOPIC_KEEP_RE.sub("", lem)
        lem = lem.strip("'")
        if lem:
            out.append(lem)
    return " ".join(out)


def normalize_lexical_from_doc(doc, *, eng_stopwords: frozenset,
                               reddit_stopwords: frozenset) -> str:
    """Build alphabetic, lemmatized text without stopwords."""
    out = []
    for t in doc:
        if t.is_space:
            continue
        lem = t.lemma_.lower().strip()
        lem = _LEX_KEEP_RE.sub("", lem)
        if len(lem) <= 1:
            continue
        if lem in eng_stopwords or lem in reddit_stopwords:
            continue
        out.append(lem)
    return " ".join(out)


def estimate_transformer_tokens(text: str) -> int:
    """Estimate subword count as ``ceil(words / 0.75)``."""
    import math
    w = token_count(text)
    return int(math.ceil(w / 0.75)) if w else 0
