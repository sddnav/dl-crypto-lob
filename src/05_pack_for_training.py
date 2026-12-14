"""
05_pack_for_training.py

Packs the labelled feature files into one compact file per symbol for GPU training.
Windows are not materialised: the training notebook cuts the 100-second windows on the
GPU on the fly, so storage stays linear in the number of seconds.

Per symbol it keeps
  * the 40 order-book inputs in DeepLOB order per level
        ask_price_i, ask_qty_i, bid_price_i, bid_qty_i   (i = 1..10),
    standardised with training-period mean/std, clipped to +-10, stored as float16;
  * labels label_10s .. label_300s (-1/0/+1), realised returns ret_mid_10s .. ret_mid_300s,
    past_ret_10s (naive baseline), was_filled, split and timestamp.

Output: data_packed/{SYMBOL}.parquet and data_packed/norm_stats.json

Usage:
    python src/05_pack_for_training.py
    python src/05_pack_for_training.py --symbols SOLUSDT DOGEUSDT
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_LEVELS = 10
HORIZONS = [10, 30, 60, 300]
CLIP = 10.0
FILE_RE = re.compile(r"^([A-Z0-9]+)_(\d{8})_features\.parquet$")

# DeepLOB input order: for each level ask price, ask size, bid price, bid size
FEATURES = []
for i in range(1, N_LEVELS + 1):
    FEATURES += [f"ask_price{i}_norm", f"ask_qty{i}_norm", f"bid_price{i}_norm", f"bid_qty{i}_norm"]
QTY_FEATURES = [c for c in FEATURES if "_qty" in c]
LABELS = [f"label_{h}s" for h in HORIZONS]
RETURNS = [f"ret_mid_{h}s" for h in HORIZONS]
EXTRA = ["past_ret_10s", "was_filled", "split"]
KEEP_SPLITS = ("train", "val", "test", "holdout")


def list_files(folder: Path) -> dict[str, list[Path]]:
    out: dict[str, list[tuple[str, Path]]] = {}
    for p in folder.glob("*_features.parquet"):
        m = FILE_RE.match(p.name)
        if m:
            out.setdefault(m.group(1), []).append((m.group(2), p))
    return {s: [p for _, p in sorted(v)] for s, v in out.items()}


def prepare_raw(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].astype("float32")
    # rolling 10 s z-scores explode when the queue size did not change (std ~ 0); cap them first
    x[QTY_FEATURES] = x[QTY_FEATURES].clip(-CLIP, CLIP)
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("processed/features"))
    ap.add_argument("--out", type=Path, default=Path("data_packed"))
    ap.add_argument("--symbols", nargs="*", default=None)
    args = ap.parse_args()

    files = list_files(args.features)
    if not files:
        print(f"No *_features.parquet files in {args.features}")
        return 1
    symbols = args.symbols or sorted(files)
    args.out.mkdir(parents=True, exist_ok=True)
    stats_all = {}

    needed = FEATURES + LABELS + RETURNS + EXTRA
    for symbol in symbols:
        if symbol not in files:
            print(f"{symbol}: no files, skipped")
            continue
        paths = files[symbol]
        first = pd.read_parquet(paths[0])
        missing = [c for c in needed if c not in first.columns]
        if missing:
            print(f"{symbol}: columns missing {missing[:5]} ... run src/04_labels_edge.py first")
            return 1

        # pass 1: mean / std of every input over the TRAINING days only
        s1 = np.zeros(len(FEATURES)); s2 = np.zeros(len(FEATURES)); n = np.zeros(len(FEATURES))
        for p in paths:
            df = pd.read_parquet(p, columns=FEATURES + ["split"])
            if df["split"].iloc[0] != "train":
                continue
            x = prepare_raw(df).to_numpy(dtype="float64")
            ok = np.isfinite(x)
            s1 += np.where(ok, x, 0).sum(0); s2 += np.where(ok, x * x, 0).sum(0); n += ok.sum(0)
        if n.min() == 0:
            print(f"{symbol}: no training days found, skipped")
            continue
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-24))
        stats_all[symbol] = {"features": FEATURES, "mean": mean.tolist(), "std": std.tolist()}

        # pass 2: standardise every day and stack the days in time order
        parts = []
        for p in paths:
            df = pd.read_parquet(p, columns=needed)
            if df["split"].iloc[0] not in KEEP_SPLITS:
                continue
            x = (prepare_raw(df).to_numpy(dtype="float32") - mean) / std
            x = np.nan_to_num(np.clip(x, -CLIP, CLIP), nan=0.0).astype("float16")
            part = pd.DataFrame(x, columns=FEATURES, index=df.index)
            for c in LABELS:
                part[c] = df[c].astype("float32").astype("float16")   # NaN where the future is unknown
            for c in RETURNS + ["past_ret_10s"]:
                part[c] = df[c].astype("float32")
            part["was_filled"] = df["was_filled"].astype(bool)
            part["split"] = df["split"].astype("category")
            parts.append(part)
        out = pd.concat(parts)
        out["split"] = out["split"].astype("category")
        out = out.reset_index()
        dst = args.out / f"{symbol}.parquet"
        out.to_parquet(dst, compression="zstd", index=False)
        counts = out["split"].value_counts().to_dict()
        print(f"{symbol}: {len(out):,} rows -> {dst} ({dst.stat().st_size/1e6:.0f} MB)  "
              + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())))

    (args.out / "norm_stats.json").write_text(json.dumps(stats_all, indent=1))
    print(f"\nDone. Upload '{args.out}' as a Kaggle dataset (or copy it to your GPU machine).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
