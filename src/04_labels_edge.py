"""
04_labels_edge.py

Run after 03_features.py.

1. Chronological splits
       train     2026-10-01 .. 2026-10-24
       val       2026-10-25 .. 2026-10-30
       test      2026-10-31 .. 2026-11-04
       holdout   2026-11-05 .. 2026-11-18   (not used for model selection)
   Other days get split = "unused".

2. Labels (all thresholds fitted on the training period only)
       label_{H}s          tertiles of ret_avg_{H}s                       -1 / 0 / +1
       label_cost_{H}s     sign of ret_avg_{H}s if |ret_avg| > cost       -1 / 0 / +1
       smoothed_label_10s  tertiles of smoothed_ret_10s (comparison only)
       regime_vol          1 if rv_60s > training median
       label               copy of label_{main horizon}s

3. Edge report (training period)
   * oracle_gross_bps: mean return of trading in the direction of a perfectly known
     label (entry and exit at the mid) -- an upper bound for any model;
   * oracle_net_bps: the same after the round-trip cost;
   * naive_rule_agreement: share of non-flat labels whose sign equals the sign of the
     past 10 s return. 0.5 means the label is not known from the past; values far
     above 0.5 mean the label partly describes the past.

Outputs: reports/label_thresholds.csv, reports/edge_report.csv, reports/edge_by_horizon.png

Usage:
    python src/04_labels_edge.py                 # taker cost, 11 bps round trip
    python src/04_labels_edge.py --cost-bps 4    # maker cost, 4 bps round trip

Costs: Bybit non-VIP USDT perpetual fees are 0.055 % taker and 0.020 % maker per side.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = [10, 30, 60, 300]
SPLITS = {
    "train": ("2026-10-01", "2026-10-24"),
    "val": ("2026-10-25", "2026-10-30"),
    "test": ("2026-10-31", "2026-11-04"),
    "holdout": ("2026-11-05", "2026-11-18"),
}
FILE_RE = re.compile(r"^([A-Z0-9]+)_(\d{8})_features\.parquet$")


def split_of(day: str) -> str:
    d = pd.Timestamp(day)
    for name, (start, end) in SPLITS.items():
        if pd.Timestamp(start) <= d <= pd.Timestamp(end):
            return name
    return "unused"


def tertile_label(x: pd.Series, q_low: float, q_high: float) -> pd.Series:
    lab = pd.Series(np.nan, index=x.index, dtype="float32")
    lab[x <= q_low] = -1
    lab[(x > q_low) & (x < q_high)] = 0
    lab[x >= q_high] = 1
    return lab


def cost_label(x: pd.Series, cost: float) -> pd.Series:
    lab = pd.Series(np.nan, index=x.index, dtype="float32")
    lab[x.abs() <= cost] = 0
    lab[x > cost] = 1
    lab[x < -cost] = -1
    return lab


def direction_agreement(predictor: pd.Series, label: pd.Series) -> float:
    """Share of rows (label != 0, predictor != 0) where sign(predictor) == label."""
    mask = label.notna() & (label != 0) & predictor.notna() & (predictor != 0)
    if mask.sum() == 0:
        return np.nan
    return float((np.sign(predictor[mask]) == label[mask]).mean())


def oracle_bps(label: pd.Series, realised_ret: pd.Series) -> tuple[float, float]:
    """Mean return (bps) of trading in the label's direction; also the share of seconds traded."""
    mask = label.notna() & (label != 0) & realised_ret.notna()
    if mask.sum() == 0:
        return np.nan, 0.0
    gross = (label[mask] * realised_ret[mask]).mean() * 1e4
    return float(gross), float(mask.mean())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("processed/features"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--cost-bps", type=float, default=11.0)
    parser.add_argument("--main-horizon", type=int, default=10, choices=HORIZONS)
    args = parser.parse_args()

    files: dict[str, list[tuple[str, Path]]] = {}
    for p in sorted(args.features.glob("*_features.parquet")):
        m = FILE_RE.match(p.name)
        if m:
            files.setdefault(m.group(1), []).append((m.group(2), p))
    if not files:
        print(f"No *_features.parquet files in {args.features}. Run src/03_features.py first.", file=sys.stderr)
        return 1
    args.reports.mkdir(parents=True, exist_ok=True)
    cost = args.cost_bps / 1e4

    need = (["spread_bps", "rv_60s", "smoothed_ret_10s", "ret_mid_10s_from_t1", "past_ret_10s"]
            + [f"ret_avg_{h}s" for h in HORIZONS] + [f"ret_mid_{h}s" for h in HORIZONS])

    threshold_rows, report_rows = [], []

    for symbol, day_files in files.items():
        train_files = [p for d, p in day_files if split_of(d) == "train"]
        if not train_files:
            print(f"{symbol}: no training days found, skipped", file=sys.stderr)
            continue
        train = pd.concat([pd.read_parquet(p, columns=need) for p in train_files], ignore_index=True)

        # ---- thresholds from TRAIN only ----
        thr = {"symbol": symbol, "train_days": len(train_files),
               "rv_median": float(train["rv_60s"].median())}
        for h in HORIZONS:
            thr[f"q_low_{h}s"] = float(train[f"ret_avg_{h}s"].quantile(1 / 3))
            thr[f"q_high_{h}s"] = float(train[f"ret_avg_{h}s"].quantile(2 / 3))
        thr["smoothed_q_low_10s"] = float(train["smoothed_ret_10s"].quantile(1 / 3))
        thr["smoothed_q_high_10s"] = float(train["smoothed_ret_10s"].quantile(2 / 3))
        threshold_rows.append(thr)

        # ---- edge report on TRAIN ----
        smooth_lab = tertile_label(train["smoothed_ret_10s"], thr["smoothed_q_low_10s"], thr["smoothed_q_high_10s"])
        for h in HORIZONS:
            new_lab = tertile_label(train[f"ret_avg_{h}s"], thr[f"q_low_{h}s"], thr[f"q_high_{h}s"])
            c_lab = cost_label(train[f"ret_avg_{h}s"], cost)
            g_new, share_new = oracle_bps(new_lab, train[f"ret_mid_{h}s"])
            g_cost, share_cost = oracle_bps(c_lab, train[f"ret_mid_{h}s"])
            row = {
                "symbol": symbol,
                "horizon_s": h,
                "median_spread_bps": float(train["spread_bps"].median()),
                "tertile_threshold_bps": float(max(abs(thr[f"q_low_{h}s"]), abs(thr[f"q_high_{h}s"])) * 1e4),
                "share_moves_above_cost": float((train[f"ret_mid_{h}s"].abs() > cost).mean()),
                "oracle_gross_bps": g_new,
                "oracle_net_bps": g_new - args.cost_bps,
                "oracle_costlabel_gross_bps": g_cost,
                "oracle_costlabel_net_bps": g_cost - args.cost_bps,
                "costlabel_share_traded": share_cost,
                "naive_rule_agreement_forward": direction_agreement(train["past_ret_10s"], new_lab),
            }
            if h == 10:
                g_old, _ = oracle_bps(smooth_lab, train["ret_mid_10s_from_t1"])
                row["smoothed_label_oracle_gross_bps"] = g_old
                row["smoothed_label_oracle_net_bps"] = g_old - args.cost_bps
                row["naive_rule_agreement_smoothed"] = direction_agreement(train["past_ret_10s"], smooth_lab)
            report_rows.append(row)
        print(f"{symbol}: thresholds fitted on {len(train_files)} training days")

        # ---- write labels into every feature file of this symbol ----
        for day, path in day_files:
            df = pd.read_parquet(path)
            df["split"] = split_of(day)
            for h in HORIZONS:
                df[f"label_{h}s"] = tertile_label(df[f"ret_avg_{h}s"], thr[f"q_low_{h}s"], thr[f"q_high_{h}s"])
                df[f"label_cost_{h}s"] = cost_label(df[f"ret_avg_{h}s"], cost)
            df["smoothed_label_10s"] = tertile_label(df["smoothed_ret_10s"], thr["smoothed_q_low_10s"], thr["smoothed_q_high_10s"])
            df["regime_vol"] = np.where(df["rv_60s"].isna(), np.nan,
                                        (df["rv_60s"] > thr["rv_median"]).astype("float32"))
            df["label"] = df[f"label_{args.main_horizon}s"]
            df.to_parquet(path, index=False, compression="zstd")
        print(f"{symbol}: labels written to {len(day_files)} files")

    thr_df = pd.DataFrame(threshold_rows)
    rep = pd.DataFrame(report_rows)
    thr_df.to_csv(args.reports / "label_thresholds.csv", index=False)
    rep.to_csv(args.reports / "edge_report.csv", index=False)

    # ---- readable summary ----
    pd.set_option("display.width", 160)
    print("\nEDGE REPORT (training period, cost = %.1f bps round trip)" % args.cost_bps)
    print(rep[["symbol", "horizon_s", "median_spread_bps", "tertile_threshold_bps",
               "share_moves_above_cost", "oracle_gross_bps", "oracle_net_bps"]].round(3).to_string(index=False))
    cmp = rep[rep["horizon_s"] == 10][["symbol", "naive_rule_agreement_smoothed", "naive_rule_agreement_forward",
                                       "smoothed_label_oracle_gross_bps"]]
    print("\nTrailing-smoothed vs forward-mean label, 10 s horizon:")
    print(cmp.round(3).to_string(index=False))

    # ---- chart ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for symbol, sub in rep.groupby("symbol"):
            axes[0].plot(sub["horizon_s"], sub["oracle_gross_bps"], marker="o", label=symbol)
        axes[0].axhline(args.cost_bps, color="black", linestyle="--", linewidth=1, label=f"cost {args.cost_bps:g} bps")
        axes[0].set_xscale("log")
        axes[0].set_xticks(HORIZONS)
        axes[0].set_xticklabels([f"{h}s" for h in HORIZONS])
        axes[0].set_xlabel("Horizon")
        axes[0].set_ylabel("Gross return per trade (bps)")
        axes[0].set_title("Perfect-label trader vs. trading cost")
        axes[0].legend(fontsize=8)

        x = np.arange(len(cmp))
        axes[1].bar(x - 0.2, cmp["naive_rule_agreement_smoothed"], width=0.4, label="trailing-smoothed label")
        axes[1].bar(x + 0.2, cmp["naive_rule_agreement_forward"], width=0.4, label="forward-mean label")
        axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(cmp["symbol"], rotation=0, fontsize=8)
        axes[1].set_ylabel("Agreement with 'sign of last 10 s'")
        axes[1].set_title("How much of the label is already known at t?")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.reports / "edge_by_horizon.png", dpi=150)
        print(f"\nChart saved to {args.reports / 'edge_by_horizon.png'}")
    except Exception as exc:  # the numbers are in the CSV either way
        print(f"Chart skipped ({exc})")

    print(f"Tables saved to {args.reports}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
