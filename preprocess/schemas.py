"""Raw record validation and shared output schemas."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

POST_EXPECTED_FIELDS = [
    "_data_type", "_window", "_window_start", "_window_end",
    "author", "author_flair_text", "author_fullname", "created_utc",
    "distinguished", "id", "link_flair_text", "num_comments", "over_18",
    "retrieved_on", "score", "selftext", "spoiler", "subreddit",
    "subreddit_id", "title", "url",
]

POST_REQUIRED_FIELDS = [
    "id", "author", "created_utc", "subreddit", "title", "selftext",
    "score", "num_comments", "_window", "_window_start", "_window_end",
]

COMMENT_EXPECTED_FIELDS = [
    "_data_type", "_window", "_window_start", "_window_end",
    "author", "author_flair_text", "author_fullname", "body", "created_utc",
    "distinguished", "id", "link_id", "parent_id", "retrieved_on", "score",
    "subreddit", "subreddit_id",
]

COMMENT_REQUIRED_FIELDS = [
    "id", "author", "created_utc", "subreddit", "body", "link_id",
    "parent_id", "score", "_window", "_window_start", "_window_end",
]

VALID_WINDOWS = {
    "window_1_pre_invasion",
    "window_2_early_invasion",
    "window_3_energy_crisis_peak",
    "window_4_nord_stream_infrastructure",
}

# Drop reason codes are shared by logs and reports.
FIELD_MISSING = "FIELD_MISSING"
UNKNOWN_DOCUMENT_TYPE = "UNKNOWN_DOCUMENT_TYPE"
INVALID_CREATED_UTC = "INVALID_CREATED_UTC"
INVALID_SCORE = "INVALID_SCORE"
INVALID_WINDOW = "INVALID_WINDOW"
MALFORMED_JSON = "MALFORMED_JSON"
BOT_AUTOMODERATOR = "BOT_AUTOMODERATOR"
BOT_BLOCKLIST = "BOT_BLOCKLIST"
DUPLICATE_ID = "DUPLICATE_ID"
DUPLICATE_EXACT_TEXT = "DUPLICATE_EXACT_TEXT"
NEAR_DUPLICATE = "NEAR_DUPLICATE"
NON_ENGLISH = "NON_ENGLISH"
LANGUAGE_DETECTION_ERROR = "LANGUAGE_DETECTION_ERROR"
LANGUAGE_TOO_SHORT = "LANGUAGE_TOO_SHORT"
TEXT_DELETED_REMOVED = "TEXT_DELETED_REMOVED"
TEXT_BLANK = "TEXT_BLANK"
SHORT_TITLE_ONLY_POST = "SHORT_TITLE_ONLY_POST"
SHORT_SELFPOST = "SHORT_SELFPOST"
SHORT_COMMENT = "SHORT_COMMENT"
LOW_SCORE = "LOW_SCORE"

DOCUMENT_TYPE_POST = "post"
DOCUMENT_TYPE_COMMENT = "comment"


@dataclass
class ValidationResult:
    """Outcome of validating a single raw record."""
    ok: bool
    document_type: Optional[str] = None
    reason_code: Optional[str] = None
    message: Optional[str] = None


def infer_document_type(record: dict) -> Optional[str]:
    """Infer post or comment from ``_data_type`` and record fields."""
    dt = record.get("_data_type")
    if isinstance(dt, str):
        d = dt.strip().lower()
        if d in ("posts", "post"):
            return DOCUMENT_TYPE_POST
        if d in ("comments", "comment"):
            return DOCUMENT_TYPE_COMMENT
    if "title" in record and record.get("title") is not None:
        return DOCUMENT_TYPE_POST
    if "body" in record and "parent_id" in record:
        return DOCUMENT_TYPE_COMMENT
    return None


def _coerce_int(value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        try:
            return int(s)
        except ValueError:
            try:
                return int(float(s))
            except ValueError:
                return None
    return None


def validate_record(record: dict) -> ValidationResult:
    """Validate one raw record without rejecting deleted authors."""
    document_type = infer_document_type(record)
    if document_type is None:
        return ValidationResult(False, None, UNKNOWN_DOCUMENT_TYPE,
                                "Could not infer post/comment from _data_type or fields")

    required = (POST_REQUIRED_FIELDS if document_type == DOCUMENT_TYPE_POST
                else COMMENT_REQUIRED_FIELDS)

    # Empty selftext is valid for link and title-only posts.
    missing = [f for f in required if f not in record]
    if missing:
        return ValidationResult(False, document_type, FIELD_MISSING,
                                f"Missing required field(s): {','.join(missing)}")

    cu = _coerce_int(record.get("created_utc"))
    if cu is None or cu <= 0:
        return ValidationResult(False, document_type, INVALID_CREATED_UTC,
                                f"created_utc not a valid epoch: {record.get('created_utc')!r}")

    if _coerce_int(record.get("score")) is None:
        return ValidationResult(False, document_type, INVALID_SCORE,
                                f"score not numeric: {record.get('score')!r}")

    if record.get("_window") not in VALID_WINDOWS:
        return ValidationResult(False, document_type, INVALID_WINDOW,
                                f"Unknown window: {record.get('_window')!r}")

    return ValidationResult(True, document_type)


# Superset used to keep interim parquet schemas stable across document types.
CANONICAL_IDENTITY = [
    "id", "document_type", "subreddit", "subreddit_id",
    "source_file", "source_line_number", "source_file_size_bytes",
]

CANONICAL_METADATA = [
    "window", "window_start", "window_end",
    "created_utc", "created_datetime_utc",
    "year", "month", "year_month", "uniform_month_bin",
    "score", "author", "author_deleted_flag", "distinguished",
]

METADATA_OUTPUT_COLUMNS = [
    "id", "document_type", "subreddit", "window", "window_start", "window_end",
    "created_utc", "created_datetime_utc", "year", "month", "year_month",
    "uniform_month_bin", "score", "score_percentile_within_subreddit_month",
    "author", "author_deleted_flag", "distinguished",
    "source_file", "source_line_number",
    "original_text_token_count", "structural_clean_token_count",
    "text_topic_token_count", "text_lexical_token_count",
    "transformer_token_count_estimate", "transformer_over_512_flag",
    "contains_url_flag", "contains_markdown_flag", "contains_blockquote_flag",
    "contains_edit_marker_flag", "deletion_flag", "megathread_flag",
    "title", "selftext_status", "num_comments", "url", "over_18", "spoiler",
    "link_flair_text",
    "link_id", "parent_id", "body_status",
]
