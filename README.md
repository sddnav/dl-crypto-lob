# Accuracy vs. Tradability: Deep Learning on Crypto Limit Order Books

This project examines whether deep learning models trained on limit order book (LOB) data predict short-term price moves well enough to trade profitably after costs. This project builds an end-to-end pipeline on public Bybit order book data for five USDT perpetual contracts. It compares four deep learning architectures (CNN1, DeepLOB, HLOB, T-KAN) with simple baselines and evaluates them on two scales:

* **classification**: accuracy and macro-F1, as commonly reported in the literature;
* **tradability**: return per trade in basis points (bps), with real exchange fees and bid/ask execution, on a two-week holdout period that played no role in model development.

**Summary of findings**

1. **The label design determines what a model can learn.** A trailing-smoothed label, a common choice in LOB studies, agrees 87–93% with the direction of the *past* 10 seconds. A forward-mean label, used here, removes this effect (52–55%).
2. **The cost hurdle is high.** Even a *perfect* forecast earns 3.7–6.5 bps per trade at a 1-minute horizon, below the 11 bps taker cost for every instrument.
3. **At 1 minute, the models carry a real and persistent signal.** The most confident signals earn roughly 0.2–1.2 bps per trade before costs. The effect is statistically significant (t > 2) on validation, test and the untouched holdout for most model–instrument pairs.
4. **That signal is too small to trade.** Across 4 models × 5 instruments × 3 confidence levels, no configuration covers costs. The best is 1.9 bps gross, compared with 4 bps for an optimistic maker scenario and 11 bps plus the spread for taker execution.
5. **Accuracy and returns diverge, and model complexity does not improve returns.** The most accurate instruments (BTC, ETH: up to 47%) offer the least room for profit. A logistic regression on the current book snapshot earns about as much per trade as the deep models (0.53 vs. 0.05–0.75 bps).
6. **At 5 minutes, no result survives robustness checks.** Apparent returns of 4–12 bps shrink and lose significance once trades are counted without overlap. They are mostly one-directional bets on drift during the test week.
7. **Where the information sits depends on the tick size.** For large-tick instruments (DOGE, SOL, XRP) the models rely on queue sizes. For small-tick instruments (BTC, ETH) they rely on price levels.

![Holdout returns vs. costs](reports/holdout_gross_vs_cost.png)

---

## Data

| | |
|---|---|
| Source | Bybit public historical order book data (USDT perpetual contracts) |
| Instruments | BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, DOGEUSDT |
| Period | 1 Oct – 18 Nov 2026 (49 days, 245 symbol-days, ≈ 21 million one-second snapshots) |
| Representation | top 10 levels per side, sampled once per second (last book state in each second) |
| Data quality | crossed books removed; at most 53 seconds per symbol-day without an update (forward-filled and flagged) |

Raw data is not included in this repository (several tens of GB). It can be downloaded from Bybit's *Historical Data* page.

## Pipeline

| Step | File | Output |
|---|---|---|
| 1 | `src/01_bybit_to_lob1s.py` | rebuilds the order book from snapshot/delta messages and samples it once per second |
| 2 | `src/02_check_coverage.py` | lists missing symbol-days |
| 3 | `src/03_features.py` | book features, normalised inputs, future returns for 10 s / 30 s / 60 s / 300 s |
| 4 | `src/04_labels_edge.py` | chronological splits, labels, edge report and chart |
| 5 | `src/05_pack_for_training.py` | one compact file per symbol (inputs standardised on training data, spread and volatility regime for the backtest) |
| 6 | `notebooks/06_train_models.ipynb` | baselines and four deep models, test-period evaluation, robustness check |
| 7 | `notebooks/07_holdout_backtest.ipynb` | retraining, economic backtest on the holdout, cost and regime analysis, feature importance |

The 100-second input windows are cut on the GPU during training rather than stored on disk. This keeps storage linear in the number of seconds: a few hundred MB per symbol instead of tens of GB. Notebooks 06 and 07 run on a single NVIDIA T4. With fixed seeds, repeated runs reproduce the same results.

## Methodology

**Splits (chronological).** train 1–24 Oct · validation 25–30 Oct · test 31 Oct – 4 Nov · holdout 5–18 Nov. Within each split, the last *H* seconds are removed so that no label looks into the following period. The holdout is used only once, in notebook 07, after all modelling choices were fixed on validation and test.

**Labels.** For horizon *H*, the target is the log return from the current mid to the mean mid over the next *H* seconds. It is split into tertiles (down / flat / up) with thresholds fitted on the training period only. For comparison, a trailing-smoothed label is computed as the change of a 20-second trailing mean over 10 seconds. This design is common in the LOB literature, but half of its window lies in the past.

**Inputs.** Ten price levels and sizes per side: prices relative to the mid, sizes as rolling 10-second z-scores. All inputs are standardised with training-period statistics.

**Models.** All four deep models receive the same 100 s × 40 input and the same training setup:
* Adam, learning rate 10⁻³, batch size 256;
* early stopping on validation loss (patience 3, at most 15 epochs);
* training samples every 5 seconds (every 10 seconds for HLOB in notebook 07), mixed precision.

| Model | Idea | Reference |
|---|---|---|
| Majority class | always predicts the most frequent training label | – |
| Naive momentum | sign of the past 10-second return | – |
| Logistic regression | linear model on the current book snapshot | – |
| CNN1 | small convolutional network over the time × feature window | Tsantekidis et al. (2017) |
| DeepLOB | convolutions over price/size and bid/ask pairs, inception module, LSTM | Zhang, Zohren & Roberts (2019) |
| HLOB | convolutions over groups of levels that move together, selected by a Triangulated Maximally Filtered Graph on training-period mutual information, LSTM | Briola, Bartolucci & Aste (2025) |
| T-KAN | two-layer LSTM encoder with a Kolmogorov–Arnold network head (B-spline activations), L1-regularised | after Makinde (2026) |

**Evaluation.**
* *Test period (notebook 06):* classification metrics, and the mean return per trade when trading the predicted direction at the mid and closing after *H* seconds. This is reported for all signals and for the 20% and 5% most confident ones.
* *Robustness:* the same with non-overlapping trades (a new trade opens only after the previous one has closed), on validation and test side by side.
* *Holdout backtest (notebook 07):*
  * Confidence thresholds are fixed on the validation period and applied unchanged to the holdout.
  * Trades are non-overlapping.
  * Three execution scenarios: gross (mid, no fees); taker (buy at the ask, sell at the bid, plus 2 × 0.055% fees); maker (mid plus 2 × 0.020% fees, assuming fills without adverse selection).
  * Reported: return per trade, t-statistic, hit rate, daily PnL, Sharpe ratio, drawdown, results by volatility regime, and permutation feature importance.

## Results

### 1. Upper bound: what a perfect forecast would earn

![Edge by horizon](reports/edge_by_horizon.png)

| Gross bps per trade, perfect forecast | 10 s | 30 s | 1 min | 5 min |
|---|---|---|---|---|
| BTC | 1.5 | 2.6 | 3.7 | 8.0 |
| ETH | 2.0 | 3.5 | 4.9 | 10.9 |
| SOL | 2.5 | 4.4 | 6.2 | **13.7** |
| XRP | 2.4 | 4.2 | 5.9 | **13.2** |
| DOGE | 2.7 | 4.6 | 6.5 | **14.5** |

Instruments with a larger tick size relative to price (DOGE, SOL, XRP) offer the most room. BTC, with the smallest relative tick, offers the least. This is consistent with Briola, Bartolucci & Aste (2025a), who show that microstructure shapes how useful deep LOB forecasts are.

### 2. Label design

| | BTC | ETH | SOL | XRP | DOGE |
|---|---|---|---|---|---|
| Agreement with past 10 s, trailing-smoothed label | 87% | 87% | 91% | 90% | 93% |
| Agreement with past 10 s, forward-mean label | 54% | 52% | 54% | 54% | 55% |
| Perfect-forecast return, trailing-smoothed label (bps) | 0.6 | 0.8 | 1.1 | 1.0 | 1.1 |

The trailing-smoothed label is largely known at prediction time. Even a perfect forecast of it would earn about 1 bps per trade.

### 3. Model comparison on the test period (31 Oct – 4 Nov, 1-minute horizon)

Accuracy (chance ≈ 33%):

| | DOGE | SOL | XRP | ETH | BTC |
|---|---|---|---|---|---|
| Naive momentum | 39.6% | 38.4% | 39.0% | 38.4% | 42.1% |
| Logistic regression | 35.2% | 36.8% | 34.4% | 39.5% | 42.2% |
| CNN1 | 43.4% | 40.3% | **44.3%** | 43.8% | 46.2% |
| DeepLOB | 40.6% | 40.5% | 37.0% | 43.7% | 46.2% |
| HLOB | 41.1% | **42.6%** | 37.1% | **44.8%** | **46.9%** |
| T-KAN | 35.7% | 36.4% | 31.9% | 44.0% | 46.3% |

Mean return per trade, 5% most confident signals (bps, before costs):

| | DOGE | SOL | XRP | ETH | BTC |
|---|---|---|---|---|---|
| Naive momentum | 0.12 | 0.19 | 0.03 | −0.13 | 0.07 |
| Logistic regression | 0.95 | 0.82 | 0.81 | 0.45 | 0.52 |
| CNN1 | 0.92 | 0.18 | 0.58 | −0.58 | **0.88** |
| DeepLOB | 0.88 | **1.53** | 0.60 | 0.03 | 0.47 |
| HLOB | **1.22** | 0.96 | **0.92** | 1.05 | 0.49 |
| T-KAN | 1.19 | 0.65 | 0.29 | **1.20** | 0.53 |

* No architecture dominates. Accuracy rankings and return rankings disagree: CNN1 reaches 43.8% on ETH but loses money there.
* At the 5-minute horizon the deep models become unstable. T-KAN collapses to a single class on three instruments, and HLOB overfits within two epochs. Neighbouring 5-minute labels overlap almost completely, so 24 training days contain only about 7,000 independent outcomes.

Full results for both horizons: [`reports/model_results.csv`](reports/model_results.csv).

### 4. Robustness check (non-overlapping trades, validation vs. test)

A configuration counts as robust if its 5% most confident signals earn a positive return with t > 2 on **both** validation and test.

| Horizon | Robust configurations (CNN1, HLOB, T-KAN × 5 instruments) |
|---|---|
| 1 minute | **12 of 15**, typically 0.4–1.4 bps per trade, t-statistics up to 12, positive on almost every day |
| 5 minutes | **0 of 15**; the largest apparent returns are one-directional (share of long trades near 0 or 1) and reverse between periods |

Full table: [`reports/robustness_check.csv`](reports/robustness_check.csv).

### 5. Economic backtest on the holdout (5–18 Nov, 1-minute horizon)

Average over the five instruments, 5% most confident signals, thresholds fixed on validation:

| Model | Trades | Gross bps / trade | Instruments with t > 2 | Net, maker (bps) | Net, taker (bps) |
|---|---|---|---|---|---|
| Naive momentum | 32,659 | −0.11 | 0 of 5 | −4.11 | −11.89 |
| Logistic regression | 80,824 | 0.53 | 5 of 5 | −3.47 | −11.23 |
| CNN1 | 37,663 | **0.75** | 5 of 5 | **−3.25** | **−11.00** |
| DeepLOB | 30,453 | 0.05 | 3 of 5 | −3.95 | −11.66 |
| HLOB | 54,313 | 0.28 | 4 of 5 | −3.72 | −11.45 |
| T-KAN | 33,127 | 0.58 | 5 of 5 | −3.42 | −11.10 |

* **The signal carries over to unseen data.** Two weeks after the training period, CNN1, T-KAN and logistic regression still earn a significant positive gross return on every instrument.
* **No configuration is profitable after costs.** The highest gross return in any model × instrument × confidence cell is 1.9 bps (DeepLOB and CNN1 on XRP, top 1%). That is less than half the optimistic maker cost. Taker execution adds the spread to the 11 bps fee: about 1.5 bps on DOGE, 1.2 bps on SOL and 0.9 bps on XRP, against below 0.1 bps on BTC and ETH.
* **Higher confidence helps, but not enough.** For CNN1 the gross return rises from 0.60 bps (top 20%) to 0.75 (top 5%) and 1.00 (top 1%), while the number of trades falls by a factor of about 5.
* **Volatility regime makes little difference.** Returns per trade in low- and high-volatility periods differ by at most 0.2 bps for every deep model. 80–88% of confident signals occur in high-volatility periods.
* **Some models turn into directional bets.** On several instruments HLOB and DeepLOB trade almost only in one direction, for example HLOB long-only on SOL and XRP. This explains their weaker holdout results despite good test accuracy.

![Cumulative holdout PnL](reports/holdout_cumulative_pnl.png)

Gross cumulative returns rise steadily for every model except naive momentum (left); after maker fees, all equity curves decline almost linearly (right). Full results: [`reports/holdout_backtest_summary.csv`](reports/holdout_backtest_summary.csv), [`reports/holdout_by_regime.csv`](reports/holdout_by_regime.csv).

### 6. Feature importance

Permutation importance replaces a group of inputs in each holdout window with the values from a randomly chosen other window, and measures the increase in log-loss.

![Feature importance](reports/feature_importance.png)

* **Large-tick instruments (DOGE, SOL, XRP):** the models rely on queue sizes. Shuffling the prices does not hurt, and sometimes slightly helps. With a large tick, price levels sit at fixed distances from the mid, so the information is in how much volume waits at each level.
* **Small-tick instruments (BTC, ETH):** the models rely mainly on price levels, especially level 10. Its distance from the mid measures how thin or deep the book is, a proxy for short-term liquidity and volatility.
* Level 1 matters for every instrument. Levels 3–8 add little.

Per-model values: [`reports/holdout_feature_importance.csv`](reports/holdout_feature_importance.csv).

## Conclusion

On one-second Bybit order book data, deep learning models extract a genuine, persistent signal about mid-price moves one minute ahead:
* accuracy is up to 14 percentage points above chance;
* the most confident signals earn a statistically significant positive return on validation, test and a two-week holdout.

The signal is worth roughly 0.2–1.2 bps per trade and at most 1.9 bps. That is a fraction of what a perfect forecast would earn, and well below the cost of trading. Higher accuracy does not translate into higher returns, deeper architectures do not beat a logistic regression on the current snapshot, and results that appear to beat costs at longer horizons disappear under non-overlapping, out-of-period evaluation. Evaluating LOB models on returns after costs, with tests designed to expose drift and overlap, changes the conclusions that accuracy alone would suggest.

## Limitations

* **Sample length.** 24 training days, 6 validation days, 5 test days and 14 holdout days from one market phase (October–November 2026). The results may not generalise to other regimes.
* **Execution model.** The backtest uses quoted prices at one-second resolution. Queue position, partial fills, latency, market impact and funding payments are ignored. The maker scenario assumes every limit order is filled at the mid without adverse selection, an optimistic assumption under which all strategies remain unprofitable.
* **Fees.** Non-VIP fee levels are used. Higher VIP tiers or rebates lower the hurdle, but not to the 1–2 bps level the signal reaches.
* **Model search.** One configuration per architecture, one seed, no hyperparameter tuning. T-KAN is a simplified variant (KAN head on an LSTM encoder rather than KAN-based LSTM gates). Better-tuned models may extract more signal, but they would need to improve returns per trade several-fold to cover costs.
* **Multiple comparisons.** Many model × instrument × horizon × threshold combinations are evaluated. Robustness checks and the holdout reduce, but do not remove, the risk of selecting chance results.
* **Resolution.** One-second sampling discards sub-second order flow, where much LOB predictability is concentrated, and where faster participants compete.

## Reproducing the results

```bash
conda env create -f environment.yml
conda activate lob

# raw Bybit files in raw/
python src/01_bybit_to_lob1s.py raw/ --out processed/lob_1s --delete-raw
python src/02_check_coverage.py
python src/03_features.py
python src/04_labels_edge.py                 # taker cost (11 bps)
python src/04_labels_edge.py --cost-bps 4    # maker cost (4 bps)
python src/05_pack_for_training.py
```

Notebooks `06_train_models.ipynb` and `07_holdout_backtest.ipynb` read the packed data from `/kaggle/input` or the working directory and require one CUDA GPU. On an NVIDIA T4, run times are approximately 7 hours (notebook 06) and 3–4 hours (notebook 07), dominated by HLOB.

## Repository structure

```
├── README.md
├── environment.yml / requirements.txt
├── src/
│   ├── 01_bybit_to_lob1s.py
│   ├── 02_check_coverage.py
│   ├── 03_features.py
│   ├── 04_labels_edge.py
│   └── 05_pack_for_training.py
├── notebooks/
│   ├── 06_train_models.ipynb
│   └── 07_holdout_backtest.ipynb
└── reports/
    ├── edge_by_horizon.png, edge_report.csv, label_design_comparison.csv
    ├── model_results.csv, robustness_check.csv
    ├── holdout_gross_vs_cost.png, holdout_cumulative_pnl.png, holdout_backtest_summary.csv, holdout_by_regime.csv
    └── feature_importance.png, holdout_feature_importance.csv
```

## References

* Briola, A., Bartolucci, S. & Aste, T. (2025a). Deep limit order book forecasting: a microstructural guide. *Quantitative Finance*, 25(7), 1101–1131.
* Briola, A., Bartolucci, S. & Aste, T. (2025b). HLOB – Information persistence and structure in limit order books. *Expert Systems with Applications*, 266, 126078.
* Makinde, A. (2026). Temporal Kolmogorov-Arnold Networks (T-KAN) for high-frequency limit order book forecasting: efficiency, interpretability, and alpha decay. arXiv:2601.02310.
* Tsantekidis, A., Passalis, N., Tefas, A., Kanniainen, J., Gabbouj, M. & Iosifidis, A. (2017). Forecasting stock prices from the limit order book using convolutional neural networks. *19th IEEE Conference on Business Informatics*, Thessaloniki.
* Zhang, Z., Zohren, S. & Roberts, S. (2019). DeepLOB: Deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.
* Bybit. Trading fee structure, USDT perpetual contracts (non-VIP: 0.055% taker, 0.020% maker).
