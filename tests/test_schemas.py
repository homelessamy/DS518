"""Unit tests for schema validation and document-type inference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "preprocess"))

import schemas  # noqa: E402


def _valid_post(**over):
    rec = {
        "_data_type": "posts", "id": "p1", "author": "alice",
        "created_utc": 1630458180, "subreddit": "climate",
        "title": "A title", "selftext": "", "score": 3, "num_comments": 0,
        "_window": "window_1_pre_invasion", "_window_start": "2021-09-01",
        "_window_end": "2022-01-31",
    }
    rec.update(over)
    return rec


def _valid_comment(**over):
    rec = {
        "_data_type": "comments", "id": "c1", "author": "bob",
        "created_utc": 1630454403, "subreddit": "climate",
        "body": "a comment", "link_id": "t3_x", "parent_id": "t1_y", "score": 1,
        "_window": "window_1_pre_invasion", "_window_start": "2021-09-01",
        "_window_end": "2022-01-31",
    }
    rec.update(over)
    return rec


def test_infer_from_data_type():
    assert schemas.infer_document_type(_valid_post()) == "post"
    assert schemas.infer_document_type(_valid_comment()) == "comment"


def test_infer_from_fields_when_data_type_missing():
    p = _valid_post()
    del p["_data_type"]
    assert schemas.infer_document_type(p) == "post"
    c = _valid_comment()
    del c["_data_type"]
    assert schemas.infer_document_type(c) == "comment"


def test_unknown_document_type():
    rec = {"_data_type": "weird", "score": 1}
    assert schemas.infer_document_type(rec) is None
    res = schemas.validate_record(rec)
    assert not res.ok and res.reason_code == schemas.UNKNOWN_DOCUMENT_TYPE


def test_valid_records_pass():
    assert schemas.validate_record(_valid_post()).ok
    assert schemas.validate_record(_valid_comment()).ok


def test_deleted_author_is_valid():
    # A deleted author is valid metadata.
    res = schemas.validate_record(_valid_post(author="[deleted]"))
    assert res.ok


def test_empty_selftext_is_valid():
    res = schemas.validate_record(_valid_post(selftext=""))
    assert res.ok


def test_missing_required_field():
    p = _valid_post()
    del p["title"]
    res = schemas.validate_record(p)
    assert not res.ok and res.reason_code == schemas.FIELD_MISSING


def test_invalid_created_utc():
    res = schemas.validate_record(_valid_post(created_utc="not-a-number"))
    assert not res.ok and res.reason_code == schemas.INVALID_CREATED_UTC
    res2 = schemas.validate_record(_valid_post(created_utc=0))
    assert not res2.ok and res2.reason_code == schemas.INVALID_CREATED_UTC


def test_invalid_score():
    res = schemas.validate_record(_valid_post(score="abc"))
    assert not res.ok and res.reason_code == schemas.INVALID_SCORE


def test_negative_score_is_valid():
    assert schemas.validate_record(_valid_post(score=-5)).ok


def test_invalid_window():
    res = schemas.validate_record(_valid_post(_window="window_99"))
    assert not res.ok and res.reason_code == schemas.INVALID_WINDOW
