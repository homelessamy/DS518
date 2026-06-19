"""Unit tests for text_utils cleaning and track normalization."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "preprocess"))

import text_utils as tu  # noqa: E402


def test_is_deleted_removed():
    assert tu.is_deleted_removed("[deleted]")
    assert tu.is_deleted_removed("[REMOVED]")
    assert tu.is_deleted_removed("  [removed] ")
    assert not tu.is_deleted_removed("a real post")
    assert not tu.is_deleted_removed(None)


def test_is_blank():
    assert tu.is_blank("")
    assert tu.is_blank("   ")
    assert tu.is_blank(None)
    assert not tu.is_blank("x")


def test_decode_entities_double_escaped():
    assert tu.decode_entities("Tom &amp;amp; Jerry") == "Tom & Jerry"
    assert tu.decode_entities("a &lt; b &gt; c") == "a < b > c"


def test_replace_urls():
    out = tu.replace_urls("see https://example.com/x?y=1 now")
    assert "URL_TOKEN" in out and "example.com" not in out
    # markdown link keeps anchor text, drops url
    out2 = tu.replace_urls("read [this article](https://news.org/a)")
    assert "this article" in out2 and "news.org" not in out2


def test_strip_markdown():
    assert "bold" in tu.strip_markdown("**bold**")
    assert "*" not in tu.strip_markdown("**bold**")
    assert tu.strip_markdown("# Heading").strip() == "Heading"
    assert "item" in tu.strip_markdown("- item")


def test_normalize_whitespace():
    assert tu.normalize_whitespace("a\n\n  b\t c ") == "a b c"


def test_remove_blockquotes():
    text = "real line\n> quoted line\n> more quote\nanother real"
    out = tu.remove_blockquotes(text)
    assert "quoted line" not in out
    assert "real line" in out and "another real" in out


def test_clean_structural_preserves_case_and_punct():
    raw = "Check &amp; SEE https://x.com! It's GREAT."
    out = tu.clean_structural(raw)
    assert "SEE" in out  # casing preserved
    assert "URL_TOKEN" in out
    assert "&" in out
    assert "!" in out  # punctuation preserved


def test_token_count():
    assert tu.token_count("one two three") == 3
    assert tu.token_count("") == 0
    assert tu.token_count(None) == 0
    assert tu.token_count("it's a test") == 3


def test_contains_flags():
    assert tu.contains_url("go to www.x.com")
    assert tu.contains_markdown("**hi**")
    assert tu.contains_blockquote("> quoted")
    assert tu.contains_edit_marker("Edit: nevermind")


def test_estimate_transformer_tokens_monotonic():
    short = tu.estimate_transformer_tokens("a b c")
    long = tu.estimate_transformer_tokens(" ".join(["word"] * 100))
    assert long > short >= 0


@pytest.mark.parametrize("text,expected_in", [
    ("The cats were running quickly", "cat"),
    ("dogs barked loudly", "dog"),
])
def test_topic_track_lemmatizes(text, expected_in):
    nlp = tu.get_nlp()
    doc = nlp(text)
    out = tu.normalize_topic_from_doc(doc)
    assert expected_in in out.split()
    assert out == out.lower()  # lowercased


def test_lexical_track_removes_stopwords():
    nlp = tu.get_nlp()
    eng = tu.english_stopwords()
    out = tu.normalize_lexical_from_doc(nlp("the cats are running"),
                                        eng_stopwords=eng, reddit_stopwords=frozenset())
    toks = out.split()
    assert "the" not in toks and "are" not in toks
    assert "cat" in toks
    # single-char tokens removed
    assert all(len(t) > 1 for t in toks)


def test_lexical_removes_reddit_stopwords():
    nlp = tu.get_nlp()
    eng = tu.english_stopwords()
    reddit = frozenset({"edit", "urltoken"})
    out = tu.normalize_lexical_from_doc(nlp("edit important climate policy"),
                                        eng_stopwords=eng, reddit_stopwords=reddit)
    assert "edit" not in out.split()
    assert "climate" in out.split()
