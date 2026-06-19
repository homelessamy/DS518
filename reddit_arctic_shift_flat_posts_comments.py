"""Collect Reddit posts and flat comments from the Arctic Shift API."""

import json
import time
import requests
from datetime import datetime, date, timedelta, timezone
from pathlib import Path


BASE_URL = "https://arctic-shift.photon-reddit.com"

CLIMATE_SUBREDDITS = [
    "climate",
    "environment",
    "climatechange",
    "sustainability",
]

POST_ONLY_SUBREDDITS = [
    "worldnews",
    "geopolitics",
    "europe",
]

POST_SUBREDDITS = CLIMATE_SUBREDDITS + POST_ONLY_SUBREDDITS

COMMENT_SUBREDDITS = CLIMATE_SUBREDDITS

WINDOWS = {
    "window_1_pre_invasion": {
        "start": "2021-09-01",
        "end": "2022-01-31",
    },
    "window_2_early_invasion": {
        "start": "2022-03-01",
        "end": "2022-04-30",
    },
    "window_3_energy_crisis_peak": {
        "start": "2022-05-01",
        "end": "2022-09-30",
    },
    "window_4_nord_stream_infrastructure": {
        "start": "2022-10-01",
        "end": "2022-12-31",
    },
}

POST_FIELDS = (
    "id,title,selftext,author,author_fullname,author_flair_text,"
    "subreddit,subreddit_id,created_utc,retrieved_on,score,num_comments,"
    "url,link_flair_text,distinguished,over_18,spoiler"
)

COMMENT_FIELDS = (
    "id,body,author,author_fullname,author_flair_text,"
    "subreddit,subreddit_id,created_utc,retrieved_on,score,"
    "link_id,parent_id,distinguished"
)

LIMIT_PER_REQUEST = 100
SLEEP_BETWEEN_REQUESTS = 1.0
SLEEP_ON_RATE_LIMIT = 60.0
MAX_RETRIES = 5

BASE_OUTPUT_DIR = Path("data/raw")


def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def ts(msg: str) -> None:
    """Print a timestamped log line."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def inclusive_end_to_exclusive_before(end_date: str) -> str:
    """Convert an inclusive end date to the API's exclusive bound."""
    end = date.fromisoformat(end_date)
    return (end + timedelta(days=1)).isoformat()


def utc_to_ymd(created_utc: int | float | str | None) -> str:
    """Convert a Reddit created_utc value to YYYY-MM-DD for logging."""
    if created_utc is None:
        return "unknown-date"

    try:
        timestamp = int(float(created_utc))
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError):
        return "unknown-date"


def count_jsonl_lines(path: Path) -> int:
    """Count lines in an existing JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def request_page(
    endpoint: str,
    params: dict,
    label: str,
) -> dict | None:
    """Request one page with retry and rate-limit handling."""
    url = f"{BASE_URL}{endpoint}"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, timeout=60)

            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining is not None:
                try:
                    if int(remaining) < 5:
                        ts(
                            f"WARNING: rate limit low for {label} "
                            f"({remaining} remaining). Sleeping {SLEEP_ON_RATE_LIMIT}s..."
                        )
                        time.sleep(SLEEP_ON_RATE_LIMIT)
                except ValueError:
                    pass

            if resp.status_code == 429:
                ts(
                    f"WARNING: rate limited for {label} (429). "
                    f"Sleeping {SLEEP_ON_RATE_LIMIT}s... "
                    f"(attempt {attempt}/{MAX_RETRIES})"
                )
                time.sleep(SLEEP_ON_RATE_LIMIT)
                continue

            if resp.status_code != 200:
                ts(
                    f"ERROR: HTTP {resp.status_code} for {label} "
                    f"on attempt {attempt}/{MAX_RETRIES}: {resp.text[:200]}"
                )
                if attempt < MAX_RETRIES:
                    time.sleep(SLEEP_BETWEEN_REQUESTS * attempt)
                    continue
                return None

            data = resp.json()

            if "error" in data:
                ts(f"ERROR: API error for {label}: {data['error']}")
                return None

            return data

        except requests.exceptions.Timeout:
            ts(f"ERROR: timeout for {label} on attempt {attempt}/{MAX_RETRIES}")
            if attempt < MAX_RETRIES:
                time.sleep(SLEEP_BETWEEN_REQUESTS * attempt * 2)

        except requests.exceptions.RequestException as e:
            ts(f"ERROR: request failed for {label} on attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(SLEEP_BETWEEN_REQUESTS * attempt)

        except json.JSONDecodeError as e:
            ts(f"ERROR: invalid JSON for {label} on attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(SLEEP_BETWEEN_REQUESTS * attempt)

    return None


def get_posts_page(
    subreddit: str,
    after: str | int,
    before: str,
) -> dict | None:
    """Fetch one page of posts from Arctic Shift."""
    params = {
        "subreddit": subreddit,
        "after": after,
        "before": before,
        "limit": LIMIT_PER_REQUEST,
        "sort": "asc",
        "fields": POST_FIELDS,
        "md2html": "false",
    }

    return request_page(
        endpoint="/api/posts/search",
        params=params,
        label=f"r/{subreddit} posts",
    )


def get_comments_page(
    subreddit: str,
    after: str | int,
    before: str,
) -> dict | None:
    """Fetch flat comments with link and parent IDs preserved."""
    params = {
        "subreddit": subreddit,
        "after": after,
        "before": before,
        "limit": LIMIT_PER_REQUEST,
        "sort": "asc",
        "fields": COMMENT_FIELDS,
        "md2html": "false",
    }

    return request_page(
        endpoint="/api/comments/search",
        params=params,
        label=f"r/{subreddit} comments",
    )


def add_collection_metadata(
    item: dict,
    data_type: str,
    window_name: str,
    window_start: str,
    window_end: str,
) -> dict:
    """Attach collection metadata without removing API fields."""
    item["_data_type"] = data_type
    item["_window"] = window_name
    item["_window_start"] = window_start
    item["_window_end"] = window_end
    return item


def collect_stream(
    *,
    subreddit: str,
    data_type: str,
    window_name: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
) -> dict:
    """Collect one subreddit and window into a JSONL file."""
    if data_type not in {"posts", "comments"}:
        raise ValueError("data_type must be either 'posts' or 'comments'")

    out_path = output_dir / f"{subreddit}_{data_type}.jsonl"

    if out_path.exists():
        total_existing = count_jsonl_lines(out_path)
        ts(f"r/{subreddit} {data_type}: file exists, skipping")
        return {
            "subreddit": subreddit,
            "data_type": data_type,
            "output_file": str(out_path),
            "total_items": total_existing,
            "pages": 0,
            "skipped_existing_file": True,
        }

    ts(f"r/{subreddit} {data_type}: writing {out_path}")

    before_api = inclusive_end_to_exclusive_before(end_date)
    after_cursor: str | int = start_date

    total_items = 0
    pages_fetched = 0
    seen_ids: set[str] = set()

    fetch_page = get_posts_page if data_type == "posts" else get_comments_page

    with out_path.open("w", encoding="utf-8") as fout:
        while True:
            response = fetch_page(
                subreddit=subreddit,
                after=after_cursor,
                before=before_api,
            )

            if response is None:
                ts(f"ERROR: stopping r/{subreddit} {data_type}")
                break

            items = response.get("data", [])
            pages_fetched += 1

            if not items:
                ts(f"r/{subreddit} {data_type}: complete")
                break

            written_this_page = 0

            for item in items:
                item_id = item.get("id")

                if item_id and item_id in seen_ids:
                    continue

                if item_id:
                    seen_ids.add(item_id)

                item = add_collection_metadata(
                    item=item,
                    data_type=data_type,
                    window_name=window_name,
                    window_start=start_date,
                    window_end=end_date,
                )

                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                written_this_page += 1

            total_items += written_this_page

            first_dt = utc_to_ymd(items[0].get("created_utc"))
            last_dt = utc_to_ymd(items[-1].get("created_utc"))

            ts(
                f"  Page {pages_fetched:3d} | "
                f"{len(items):3d} fetched / {written_this_page:3d} new {data_type} | "
                f"{first_dt} to {last_dt} | total saved: {total_items:,}"
            )

            if len(items) < LIMIT_PER_REQUEST:
                ts(f"Last page: {len(items)} items")
                break

            latest_created_utc = items[-1].get("created_utc")

            if latest_created_utc is None:
                ts("ERROR: last item has no created_utc; pagination stopped")
                break

            # Avoid fetching the final item again on the next page.
            after_cursor = int(float(latest_created_utc)) + 1

            time.sleep(SLEEP_BETWEEN_REQUESTS)

    return {
        "subreddit": subreddit,
        "data_type": data_type,
        "output_file": str(out_path),
        "total_items": total_items,
        "pages": pages_fetched,
        "skipped_existing_file": False,
    }


def collect_posts_subreddit(
    subreddit: str,
    window_name: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
) -> dict:
    """Collect posts for a subreddit/window."""
    return collect_stream(
        subreddit=subreddit,
        data_type="posts",
        window_name=window_name,
        start_date=start_date,
        end_date=end_date,
        output_dir=output_dir,
    )


def collect_comments_subreddit(
    subreddit: str,
    window_name: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
) -> dict:
    """Collect flat comments for a subreddit/window."""
    return collect_stream(
        subreddit=subreddit,
        data_type="comments",
        window_name=window_name,
        start_date=start_date,
        end_date=end_date,
        output_dir=output_dir,
    )


def print_window_summary(summary: list[dict]) -> None:
    """Print collection counts for one window."""
    ts(f"{'Subreddit':<22} {'Posts':>10} {'PostPg':>7} {'Comments':>12} {'ComPg':>7}")
    ts("-" * 78)

    total_posts = 0
    total_comments = 0

    for row in summary:
        post_result = row["posts"]
        comment_result = row.get("comments")

        post_count = post_result["total_items"]
        post_pages = post_result["pages"]

        if comment_result is None:
            comment_count_display = "posts only"
            comment_pages_display = "-"
            comment_count_for_total = 0
        else:
            comment_count_for_total = comment_result["total_items"]
            comment_count_display = f"{comment_count_for_total:,}"
            comment_pages_display = f"{comment_result['pages']:,}"

        total_posts += post_count
        total_comments += comment_count_for_total

        ts(
            f"r/{row['subreddit']:<20} "
            f"{post_count:>10,} "
            f"{post_pages:>7,} "
            f"{comment_count_display:>12} "
            f"{comment_pages_display:>7}"
        )

    ts("-" * 78)
    ts(f"{'TOTAL':<22} {total_posts:>10,} {'':>7} {total_comments:>12,}")


def main() -> None:
    ts("Reddit climate collector: Arctic Shift API")
    ts(f"Posts for     : {', '.join('r/' + s for s in POST_SUBREDDITS)}")
    ts(f"Comments for  : {', '.join('r/' + s for s in COMMENT_SUBREDDITS)}")
    ts(f"Base output   : {BASE_OUTPUT_DIR.resolve()}")

    ensure_output_dir(BASE_OUTPUT_DIR)

    all_summaries: dict[str, dict] = {}

    for window_name, window_info in WINDOWS.items():
        start_date = window_info["start"]
        end_date = window_info["end"]

        output_dir = BASE_OUTPUT_DIR / window_name
        ensure_output_dir(output_dir)

        ts(f"Collecting {window_name}")
        ts(f"Window dates : {start_date} to {end_date} inclusive")
        ts(f"API before   : {inclusive_end_to_exclusive_before(end_date)}")
        ts(f"Output dir   : {output_dir.resolve()}")

        window_summary: list[dict] = []

        for subreddit in POST_SUBREDDITS:
            post_result = collect_posts_subreddit(
                subreddit=subreddit,
                window_name=window_name,
                start_date=start_date,
                end_date=end_date,
                output_dir=output_dir,
            )

            comment_result = None

            if subreddit in COMMENT_SUBREDDITS:
                comment_result = collect_comments_subreddit(
                    subreddit=subreddit,
                    window_name=window_name,
                    start_date=start_date,
                    end_date=end_date,
                    output_dir=output_dir,
                )
            else:
                ts(f"r/{subreddit} comments: skipped (posts only)")

            window_summary.append(
                {
                    "subreddit": subreddit,
                    "posts": post_result,
                    "comments": comment_result,
                }
            )

            post_n = post_result["total_items"]
            comment_n = comment_result["total_items"] if comment_result else 0

            if comment_result is None:
                ts(f"r/{subreddit}: {post_n:,} posts saved; comments skipped")
            else:
                ts(f"r/{subreddit}: {post_n:,} posts, {comment_n:,} comments saved")

            time.sleep(2)

        total_posts = sum(row["posts"]["total_items"] for row in window_summary)
        total_comments = sum(
            row["comments"]["total_items"]
            for row in window_summary
            if row["comments"] is not None
        )

        summary_path = output_dir / "collection_summary.json"

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "collected_at": datetime.utcnow().isoformat() + "Z",
                    "window": window_name,
                    "start_date_inclusive": start_date,
                    "end_date_inclusive": end_date,
                    "api_before_exclusive": inclusive_end_to_exclusive_before(end_date),
                    "post_subreddits": POST_SUBREDDITS,
                    "comment_subreddits": COMMENT_SUBREDDITS,
                    "subreddits": window_summary,
                    "grand_total_posts": total_posts,
                    "grand_total_comments": total_comments,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        all_summaries[window_name] = {
            "start_date_inclusive": start_date,
            "end_date_inclusive": end_date,
            "api_before_exclusive": inclusive_end_to_exclusive_before(end_date),
            "summary_file": str(summary_path),
            "grand_total_posts": total_posts,
            "grand_total_comments": total_comments,
            "subreddits": window_summary,
        }

        ts(f"{window_name} complete")
        print_window_summary(window_summary)
        ts(f"Summary saved to: {summary_path}")

    master_summary_path = BASE_OUTPUT_DIR / "collection_summary_all_windows.json"

    with master_summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "collected_at": datetime.utcnow().isoformat() + "Z",
                "post_subreddits": POST_SUBREDDITS,
                "comment_subreddits": COMMENT_SUBREDDITS,
                "windows": all_summaries,
                "grand_total_posts_all_windows": sum(
                    window["grand_total_posts"] for window in all_summaries.values()
                ),
                "grand_total_comments_all_windows": sum(
                    window["grand_total_comments"] for window in all_summaries.values()
                ),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    ts("All windows complete")

    for window_name, result in all_summaries.items():
        ts(
            f"{window_name:<42} "
            f"{result['grand_total_posts']:>10,} posts | "
            f"{result['grand_total_comments']:>12,} comments"
        )

    ts("-" * 78)
    ts(f"Master summary saved to: {master_summary_path}")


if __name__ == "__main__":
    main()
