"""
Reconstruct 1-second, 10-level limit order books from Bybit historical order book files.

Input   Bybit order book dumps (*_ob200.data.zip or *.data), one file per symbol and UTC day.
Output  processed/lob_1s/{SYMBOL}_{YYYYMMDD}_1s.parquet
        columns: timestamp_utc, symbol, bid_price1..10, ask_price1..10, bid_qty1..10, ask_qty1..10

Method
    1. Stream messages line by line; files are never loaded into memory in full.
    2. Snapshot messages replace the book; delta messages update price levels (size 0 removes a level).
    3. Sample the book once per second (state after the last message in that second).
    4. Drop crossed or locked books (best bid >= best ask).
    5. Restrict output to the file's UTC date.

Usage
    python src/01_bybit_to_lob1s.py raw/ --out processed/lob_1s [--delete-raw] [--overwrite]
"""

from __future__ import annotations

import argparse
import contextlib
import heapq
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

N_LEVELS = 10
FILENAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_([A-Z0-9]+)_ob(\d+)\.data(\.zip)?$")

PRICE_QTY_COLS = (
    [f"bid_price{i}" for i in range(1, N_LEVELS + 1)]
    + [f"ask_price{i}" for i in range(1, N_LEVELS + 1)]
    + [f"bid_qty{i}" for i in range(1, N_LEVELS + 1)]
    + [f"ask_qty{i}" for i in range(1, N_LEVELS + 1)]
)


def parse_filename(path: Path) -> tuple[str, str, int]:
    """Parse (date, symbol, depth) from a Bybit file name."""
    m = FILENAME_RE.search(path.name)
    if not m:
        raise ValueError(
            f"Unexpected file name: {path.name} "
            "(expected <YYYY-MM-DD>_<SYMBOL>_ob<depth>.data[.zip])"
        )
    return m.group(1), m.group(2), int(m.group(3))


def apply_levels(side: dict[float, float], levels: list) -> None:
    """Apply [[price, size], ...] updates to one side of the book; size 0 removes the level."""
    for price_str, qty_str in levels:
        price = float(price_str)
        qty = float(qty_str)
        if qty == 0.0:
            side.pop(price, None)
        else:
            side[price] = qty


def top_levels(bids: dict[float, float], asks: dict[float, float]) -> list[float]:
    """Return the top 10 levels as one row in PRICE_QTY_COLS order (NaN-padded)."""
    best_bids = heapq.nlargest(N_LEVELS, bids)
    best_asks = heapq.nsmallest(N_LEVELS, asks)

    def pad(values: list[float]) -> list[float]:
        return values + [np.nan] * (N_LEVELS - len(values))

    return (
        pad(best_bids)
        + pad(best_asks)
        + pad([bids[p] for p in best_bids])
        + pad([asks[p] for p in best_asks])
    )


@contextlib.contextmanager
def open_raw_lines(path: Path):
    """Yield a binary line iterator for a zipped (.data.zip) or plain (.data) file."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            inner_names = [n for n in zf.namelist() if not n.endswith("/")]
            if len(inner_names) != 1:
                raise ValueError(f"{path.name}: expected 1 file inside the zip, found {inner_names}")
            with zf.open(inner_names[0]) as fh:
                yield fh
    else:
        with open(path, "rb") as fh:
            yield fh


def convert_file(path: Path) -> tuple[pd.DataFrame, dict]:
    """Reconstruct one file; return the 1-second book and a conversion log."""
    date_str, symbol, depth = parse_filename(path)

    bids: dict[float, float] = {}
    asks: dict[float, float] = {}
    have_snapshot = False
    last_u = None

    rows: list[list[float]] = []
    row_seconds: list[int] = []
    current_sec = None

    stats = {
        "messages": 0,
        "snapshots": 0,
        "deltas_before_first_snapshot": 0,
        "update_id_gaps": 0,
        "crossed_seconds_dropped": 0,
        "bad_lines": 0,
    }

    def emit(sec: int) -> None:
        """Record the current book as the state of second `sec`."""
        if not bids or not asks:
            return
        row = top_levels(bids, asks)
        best_bid, best_ask = row[0], row[N_LEVELS]
        if best_bid >= best_ask:
            stats["crossed_seconds_dropped"] += 1
            return
        rows.append(row)
        row_seconds.append(sec)

    with open_raw_lines(path) as fh:
        for raw_line in fh:
            if not raw_line.strip():
                continue
            try:
                msg = json.loads(raw_line)
                msg_type = msg["type"]
                ts_ms = int(msg["ts"])
                data = msg["data"]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                stats["bad_lines"] += 1
                continue

            stats["messages"] += 1
            sec = ts_ms // 1000

            # first message of a new second: the current book closes the previous second
            if current_sec is not None and sec > current_sec and have_snapshot:
                emit(current_sec)
            current_sec = sec if current_sec is None else max(current_sec, sec)

            if msg_type == "snapshot":
                bids.clear()
                asks.clear()
                apply_levels(bids, data.get("b", []))
                apply_levels(asks, data.get("a", []))
                have_snapshot = True
                stats["snapshots"] += 1
            elif msg_type == "delta":
                if not have_snapshot:
                    stats["deltas_before_first_snapshot"] += 1
                    continue
                u = data.get("u")
                if last_u is not None and u is not None and u != last_u + 1:
                    stats["update_id_gaps"] += 1
                apply_levels(bids, data.get("b", []))
                apply_levels(asks, data.get("a", []))
            else:
                stats["bad_lines"] += 1
                continue

            last_u = data.get("u", last_u)

    if current_sec is not None and have_snapshot:
        emit(current_sec)

    df = pd.DataFrame(rows, columns=PRICE_QTY_COLS)
    df.insert(0, "timestamp_utc", pd.to_datetime(row_seconds, unit="s", utc=True))
    df.insert(1, "symbol", symbol)

    # files may end with a message at 00:00:00 of the following day
    file_day = pd.Timestamp(date_str, tz="UTC")
    in_day = (df["timestamp_utc"] >= file_day) & (df["timestamp_utc"] < file_day + pd.Timedelta(days=1))
    stats["seconds_outside_file_date_dropped"] = int((~in_day).sum())
    df = df.loc[in_day].reset_index(drop=True)

    expected_seconds = 86_400
    log = {
        "file": path.name,
        "symbol": symbol,
        "date": date_str,
        "source_depth": depth,
        "rows_1s": len(df),
        "coverage_pct": round(100 * len(df) / expected_seconds, 2),
        "rows_missing_level10": int(df[["bid_price10", "ask_price10"]].isna().any(axis=1).sum()),
        **stats,
    }
    return df, log


def validate(df: pd.DataFrame) -> list[str]:
    """Consistency checks on a converted day; returns a list of warnings."""
    warnings = []
    if df.empty:
        return ["no rows produced"]
    if not df["timestamp_utc"].is_monotonic_increasing:
        warnings.append("timestamps are not increasing")
    if df["timestamp_utc"].duplicated().any():
        warnings.append("duplicate seconds")
    bid_prices = df[[f"bid_price{i}" for i in range(1, N_LEVELS + 1)]].to_numpy()
    ask_prices = df[[f"ask_price{i}" for i in range(1, N_LEVELS + 1)]].to_numpy()
    if (np.diff(bid_prices, axis=1) >= 0).any():
        warnings.append("bid prices not strictly decreasing across levels")
    if (np.diff(ask_prices, axis=1) <= 0).any():
        warnings.append("ask prices not strictly increasing across levels")
    if (df["bid_price1"] >= df["ask_price1"]).any():
        warnings.append("crossed book rows present")
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Bybit .data.zip/.data file or directory")
    parser.add_argument("--out", type=Path, default=Path("processed/lob_1s"), help="output directory")
    parser.add_argument("--delete-raw", action="store_true", help="delete raw files after successful conversion")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing output")
    args = parser.parse_args()

    if args.input.is_dir():
        files = sorted(list(args.input.glob("*.data.zip")) + list(args.input.glob("*.data")))
    else:
        files = [args.input]
    if not files:
        print(f"No .data.zip or .data files found in {args.input}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    logs = []

    for i, path in enumerate(files, 1):
        date_str, symbol, _ = parse_filename(path)
        out_path = args.out / f"{symbol}_{date_str.replace('-', '')}_1s.parquet"

        if out_path.exists() and not args.overwrite:
            print(f"[{i}/{len(files)}] skip (exists): {out_path.name}")
            continue

        t0 = time.time()
        try:
            df, log = convert_file(path)
        except Exception as exc:
            print(f"[{i}/{len(files)}] ERROR {path.name}: {exc}", file=sys.stderr)
            logs.append({"file": path.name, "error": str(exc)})
            continue

        warnings = validate(df)
        df.to_parquet(out_path, index=False)
        log["runtime_s"] = round(time.time() - t0, 1)
        log["warnings"] = "; ".join(warnings)
        logs.append(log)

        print(
            f"[{i}/{len(files)}] {out_path.name}: {log['rows_1s']:,} rows "
            f"({log['coverage_pct']}% of the day), {log['snapshots']} snapshots, "
            f"{log['crossed_seconds_dropped']} crossed seconds dropped, "
            f"{log['runtime_s']}s" + (f" | WARN: {log['warnings']}" if warnings else "")
        )

        if args.delete_raw and not warnings:
            path.unlink()

    log_path = args.out / "conversion_log.csv"
    new_log = pd.DataFrame(logs)
    if log_path.exists():
        new_log = pd.concat([pd.read_csv(log_path), new_log], ignore_index=True)
    new_log.to_csv(log_path, index=False)
    print(f"Log written to {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
