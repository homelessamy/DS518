#!/usr/bin/env python3
"""Add and validate the monthly ``time_index`` metadata column."""
from __future__ import annotations
import datetime as dt
import os
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

META_DIR = C.resolve("data/processed/metadata")


def time_index_from_created(created_utc: int) -> int:
    d = dt.datetime.fromtimestamp(int(created_utc), tz=dt.timezone.utc)
    return (d.year - 2021) * 12 + (d.month - 9)


def main() -> int:
    run_id = C.gen_run_id()
    log = C.JsonLogger("data/logs/task_add_time_index.log", run_id, "add_time_index")
    parts = sorted(META_DIR.rglob("*.parquet"))
    if not parts:
        raise SystemExit(f"No metadata parquet parts under {META_DIR}")
    log.info("start", parts=len(parts))

    total_rows = 0
    changed = 0
    for p in parts:
        # Reading the file directly avoids Hive partition-column conflicts.
        tbl = pq.ParquetFile(str(p)).read()
        n = tbl.num_rows
        total_rows += n
        created = tbl.column("created_utc").to_pylist()
        ti = [time_index_from_created(c) for c in created]

        if "time_index" in tbl.schema.names:
            existing = tbl.column("time_index").to_pylist()
            if existing != ti:
                bad = next((i for i in range(n) if existing[i] != ti[i]), None)
                C.write_halt(run_id, "add_time_index", "time_index_mismatch",
                             {"part": str(p), "row": bad,
                              "existing": existing[bad], "expected": ti[bad]},
                             summary=(f"HALT: {p} has a mismatched time_index at row {bad} "
                                      f"(existing={existing[bad]}, expected={ti[bad]})."))
                raise SystemExit(f"time_index mismatch in {p}")
            log.info("verified", part=p.name, rows=n)
            continue

        new_tbl = tbl.append_column("time_index", pa.array(ti, type=pa.int8()))
        tmp = p.with_suffix(".parquet.tmp")
        pq.write_table(new_tbl, tmp, compression="snappy")
        os.replace(tmp, p)
        changed += 1
        log.info("added", part=p.name, rows=n)

    log.info("done", parts=len(parts), changed=changed, total_rows=total_rows)
    print(f"time_index: processed {len(parts)} metadata parts, "
          f"{changed} modified, {total_rows:,} rows total (additive, row counts preserved).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
