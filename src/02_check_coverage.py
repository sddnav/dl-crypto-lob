"""
02_check_coverage.py

Lists which symbol-days are already converted in processed/lob_1s and which are still missing.

Usage:
    python src/02_check_coverage.py
    python src/02_check_coverage.py --start 2026-10-01 --end 2026-11-18
"""

import argparse
from pathlib import Path

import pandas as pd

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("processed/lob_1s"))
    parser.add_argument("--start", default="2026-10-01")
    parser.add_argument("--end", default="2026-11-18")
    args = parser.parse_args()

    days = pd.date_range(args.start, args.end)
    total_missing = 0

    print(f"Checking {args.folder} from {args.start} to {args.end} ({len(days)} days)\n")
    for symbol in SYMBOLS:
        missing = [
            d.strftime("%Y-%m-%d")
            for d in days
            if not (args.folder / f"{symbol}_{d.strftime('%Y%m%d')}_1s.parquet").exists()
        ]
        total_missing += len(missing)
        have = len(days) - len(missing)
        line = f"{symbol:9s} {have:3d}/{len(days)}"
        if missing:
            line += "  missing: " + ", ".join(missing)
        else:
            line += "  complete"
        print(line)

    print(f"\nTotal: {len(days) * len(SYMBOLS) - total_missing} of {len(days) * len(SYMBOLS)} symbol-days converted.")


if __name__ == "__main__":
    main()
