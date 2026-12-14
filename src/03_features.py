"""
03_features.py

Reads the 1-second order books (processed/lob_1s) and writes one feature file per
symbol-day to processed/features/{SYMBOL}_{YYYYMMDD}_features.parquet.

Per second it computes
  * book features: midprice, spread, depth, level-1 imbalance, 1 s log return,
    60 s realised volatility, normalised prices (p - mid) / mid and normalised
    quantities (rolling z-score over 10 s);
  * future returns for horizons H in {10, 30, 60, 300} s:
        ret_mid_{H}s : log mid(t+H) - log mid(t)               realised return of a mid-to-mid trade
        ret_avg_{H}s : log mean(mid(t+1..t+H)) - log mid(t)    forward-mean target used for labels
  * a trailing-smoothed target for comparison (a common label design in the LOB literature):
        smoothed_ret_10s : log s(t+10) - log s(t),  s = trailing 20 s mean of the mid
    and the past 10 s return, used in 04_labels_edge.py to measure how much of a label
    is already known at time t.

Design choices
  1. Every day is placed on a complete 1-second grid (seconds without an update are
     forward-filled and flagged in `was_filled`), so "H seconds ahead" is always H seconds.
  2. The end of the previous day and the start of the next day are loaded as well, so
     rolling windows and future returns are correct around midnight.
  3. No labels or thresholds are computed here; they are fitted on the training period
     only in 04_labels_edge.py.

Usage:
    python src/03_features.py
    python src/03_features.py --in processed/lob_1s --out processed/features --overwrite
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

N_LEVELS = 10
HORIZONS = [10, 30, 60, 300]   # seconds
SMOOTH_WINDOW = 20             # trailing mean of the mid for the smoothed comparison target
VOL_WINDOW = 60                # realised volatility window (s)
QTY_Z_WINDOW = 10              # rolling z-score window for quantities (s)
PREV_TAIL_SECONDS = 120        # warm-up taken from the previous day
EPS = 1e-12

FILE_RE = re.compile(r"^([A-Z0-9]+)_(\d{8})_1s\.parquet$")

PRICE_COLS = [f"{s}_price{i}" for s in ("bid", "ask") for i in range(1, N_LEVELS + 1)]
QTY_COLS = [f"{s}_qty{i}" for s in ("bid", "ask") for i in range(1, N_LEVELS + 1)]
BOOK_COLS = PRICE_COLS + QTY_COLS


def list_inputs(folder: Path) -> dict[str, list[str]]:
    """Returns {symbol: [sorted YYYYMMDD dates]} for all lob_1s files in the folder."""
    days: dict[str, list[str]] = {}
    for p in folder.glob("*_1s.parquet"):
        m = FILE_RE.match(p.name)
        if m:
            days.setdefault(m.group(1), []).append(m.group(2))
    return {s: sorted(d) for s, d in days.items()}


def load_book(folder: Path, symbol: str, day: str) -> pd.DataFrame:
    df = pd.read_parquet(folder / f"{symbol}_{day}_1s.parquet", columns=["timestamp_utc"] + BOOK_COLS)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df.set_index("timestamp_utc").sort_index()


def build_day(folder: Path, symbol: str, day: str, all_days: list[str]) -> pd.DataFrame:
    """Loads the day plus neighbours, computes all features, returns only this day's seconds."""
    day_start = pd.Timestamp(day, tz="UTC")
    day_end = day_start + pd.Timedelta(days=1)
    prev_day = (day_start - pd.Timedelta(days=1)).strftime("%Y%m%d")
    next_day = day_end.strftime("%Y%m%d")

    parts = []
    if prev_day in all_days:
        prev = load_book(folder, symbol, prev_day)
        parts.append(prev[prev.index >= day_start - pd.Timedelta(seconds=PREV_TAIL_SECONDS)])
    parts.append(load_book(folder, symbol, day))
    if next_day in all_days:
        nxt = load_book(folder, symbol, next_day)
        parts.append(nxt[nxt.index < day_end + pd.Timedelta(seconds=max(HORIZONS) + 5)])
    book = pd.concat(parts)
    book = book[~book.index.duplicated(keep="last")]

    # 1) complete 1-second grid; forward-fill seconds in which nothing changed
    grid = pd.date_range(book.index.min(), book.index.max(), freq="1s")
    observed = pd.Series(True, index=book.index).reindex(grid, fill_value=False)
    book = book.reindex(grid).ffill()

    out = pd.DataFrame(index=grid)
    out["was_filled"] = ~observed.values

    # 2) book features
    mid = 0.5 * (book["bid_price1"] + book["ask_price1"])
    log_mid = np.log(mid)
    out["midprice"] = mid
    out["spread"] = book["ask_price1"] - book["bid_price1"]
    out["spread_bps"] = out["spread"] / mid * 1e4
    out["depth_bid"] = book[[f"bid_qty{i}" for i in range(1, N_LEVELS + 1)]].sum(axis=1)
    out["depth_ask"] = book[[f"ask_qty{i}" for i in range(1, N_LEVELS + 1)]].sum(axis=1)
    denom = book["bid_qty1"] + book["ask_qty1"]
    out["imbalance_l1"] = np.where(denom > 0, (book["bid_qty1"] - book["ask_qty1"]) / denom, np.nan)
    out["log_return_1s"] = log_mid.diff()
    out[f"rv_{VOL_WINDOW}s"] = out["log_return_1s"].rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()

    for col in PRICE_COLS:
        out[f"{col}_norm"] = (book[col] - mid) / (mid + EPS)
    for col in QTY_COLS:
        roll = book[col].rolling(QTY_Z_WINDOW, min_periods=QTY_Z_WINDOW)
        out[f"{col}_norm"] = (book[col] - roll.mean()) / (roll.std() + EPS)

    # 3) targets: future returns (only use information AFTER t)
    for h in HORIZONS:
        out[f"ret_mid_{h}s"] = log_mid.shift(-h) - log_mid
        future_mean = mid.rolling(h, min_periods=h).mean().shift(-h)  # mean of mid(t+1..t+h)
        out[f"ret_avg_{h}s"] = np.log(future_mean) - log_mid

    # 4) comparison targets
    smooth = mid.rolling(SMOOTH_WINDOW, min_periods=SMOOTH_WINDOW).mean()
    out["smoothed_ret_10s"] = np.log(smooth.shift(-10)) - np.log(smooth)   # trailing-smoothed target
    out["ret_mid_10s_from_t1"] = log_mid.shift(-11) - log_mid.shift(-1)  # enter t+1, exit t+11
    out["past_ret_10s"] = log_mid - log_mid.shift(10)

    # 5) keep only this day's seconds
    out = out[(out.index >= day_start) & (out.index < day_end)].copy()
    float_cols = out.select_dtypes("float64").columns
    out[float_cols] = out[float_cols].astype("float32")
    # quantity z-scores do not need float32 precision; float16 halves their size on disk
    qty_norm_cols = [f"{c}_norm" for c in QTY_COLS]
    out[qty_norm_cols] = out[qty_norm_cols].clip(-60000, 60000).astype("float16")

    out.index.name = "timestamp_utc"
    out = out.reset_index()
    out.insert(1, "timestamp_berlin", out["timestamp_utc"].dt.tz_convert("Europe/Berlin"))
    out.insert(2, "symbol", symbol)
    out.insert(3, "date", pd.Timestamp(day))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="inp", type=Path, default=Path("processed/lob_1s"))
    parser.add_argument("--out", type=Path, default=Path("processed/features"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    days_by_symbol = list_inputs(args.inp)
    if not days_by_symbol:
        print(f"No *_1s.parquet files found in {args.inp}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = [(s, d) for s in sorted(days_by_symbol) for d in days_by_symbol[s]]
    for i, (symbol, day) in enumerate(jobs, 1):
        out_path = args.out / f"{symbol}_{day}_features.parquet"
        if out_path.exists() and not args.overwrite:
            print(f"[{i}/{len(jobs)}] skip (exists): {out_path.name}")
            continue
        t0 = time.time()
        try:
            df = build_day(args.inp, symbol, day, days_by_symbol[symbol])
        except Exception as exc:
            print(f"[{i}/{len(jobs)}] ERROR {symbol} {day}: {exc}", file=sys.stderr)
            continue
        df.to_parquet(out_path, index=False, compression="zstd")
        filled = int(df["was_filled"].sum())
        print(f"[{i}/{len(jobs)}] {out_path.name}: {len(df):,} rows, {filled} filled seconds, "
              f"{time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
