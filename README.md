# Accuracy vs. Tradability: Deep Learning on Crypto Limit Order Books

Can a deep learning model trained on limit order book (LOB) data predict short-term price moves well enough to trade on them after costs? This project builds an end-to-end pipeline on public Bybit order book data for five USDT perpetual contracts. It evaluates DeepLOB against simple baselines on two scales:

* **classification**: accuracy and macro-F1, as commonly reported in the literature;
* **tradability**: return per trade in basis points (bps), compared with real exchange fees.

**Summary of findings**

1. **The label design determines what a model can learn.** A trailing-smoothed label, a common choice in LOB studies, agrees 87–93% with the direction of the *past* 10 seconds. A model can score well on such a label while learning little about the future. A forward-mean label, used here, removes this effect (52–55%).
2. **The cost hurdle is high.** Even a *perfect* forecast earns only 1.5–2.7 bps per trade at a 10-second horizon. Only at 5 minutes does it exceed the 11 bps taker cost, and only for DOGE, SOL and XRP.
3. **Accuracy does not translate into tradable returns.** DeepLOB reaches 40–46% accuracy at a 1-minute horizon, where chance is 33%. Its best signals still earn at most 1.5 bps per trade before costs. The most accurate models (BTC and ETH) earn the least.
4. **The only cost-beating result does not survive robustness checks.** ETH at 5 minutes shows 12 bps per trade. With non-overlapping trades it falls to 5.7 bps (t = 1.9). Every one of those trades was long, and the same model loses money on the validation period. It is a bet on upward drift, not a predictive signal.

![Edge by horizon](reports/edge_by_horizon.png)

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
| 5 | `src/05_pack_for_training.py` | one compact file per symbol (inputs standardised on training data) |
| 6 | `notebooks/06_train_deeplob.ipynb` | baselines, DeepLOB training on a GPU, evaluation, robustness check |

The 100-second input windows are cut on the GPU during training, not stored on disk. This keeps storage linear in the number of seconds (a few hundred MB per symbol instead of tens of GB).

## Methodology

**Splits (chronological).** train 1–24 Oct · validation 25–30 Oct · test 31 Oct – 4 Nov · holdout 5–18 Nov (reserved and not used in this analysis). For each split, the last *H* seconds are removed, so that no label looks into the following period.

**Labels.** For horizon *H*, the target is the log return from the current mid to the mean mid over the next *H* seconds. It is split into tertiles (down / flat / up), with thresholds fitted on the training period only. As a comparison, a trailing-smoothed label (change of a 20-second trailing mean over 10 seconds) is computed. This design is common in the LOB literature, but half of its window lies in the past.

**Inputs.** Ten price levels and sizes per side: prices relative to the mid, sizes as rolling 10-second z-scores. All inputs are standardised with training-period statistics.

**Models.**
* *Majority class*: always predicts the most frequent training label.
* *Naive momentum*: the sign of the past 10-second return.
* *Logistic regression*: on the current book snapshot.
* *DeepLOB* (Zhang, Zohren & Roberts, 2019):
  * 100-second windows, Adam with learning rate 10⁻³, batch size 256;
  * early stopping on validation loss (patience 3, at most 15 epochs);
  * training samples every 5 seconds, mixed precision, a single NVIDIA T4.

**Evaluation.** Classification metrics on the test period. For tradability, a trade is opened in the predicted direction at the mid and closed after *H* seconds. The mean return per trade is reported for all signals and for the 20% and 5% most confident ones. Costs follow Bybit's non-VIP fees for USDT perpetuals, 0.055% taker and 0.020% maker per side, which gives 11 bps and 4 bps per round trip.

## Results

### 1. Upper bound: what a perfect forecast would earn

Gross return per trade in bps, training period. Bold values exceed the taker cost of 11 bps.

| | 10 s | 30 s | 1 min | 5 min |
|---|---|---|---|---|
| BTC | 1.5 | 2.6 | 3.7 | 8.0 |
| ETH | 2.0 | 3.5 | 4.9 | 10.9 |
| SOL | 2.5 | 4.4 | 6.2 | **13.7** |
| XRP | 2.4 | 4.2 | 5.9 | **13.2** |
| DOGE | 2.7 | 4.6 | 6.5 | **14.5** |

Instruments with a larger tick size relative to price (DOGE, SOL, XRP) offer the most room. BTC, with the smallest relative tick, offers the least. This is consistent with Briola, Bartolucci & Aste (2025), who show that microstructure shapes how useful deep LOB forecasts are.

### 2. Label design

| | BTC | ETH | SOL | XRP | DOGE |
|---|---|---|---|---|---|
| Agreement with past 10 s, trailing-smoothed label | 87% | 87% | 91% | 90% | 93% |
| Agreement with past 10 s, forward-mean label | 54% | 52% | 54% | 54% | 55% |
| Perfect-forecast return, trailing-smoothed label (bps) | 0.6 | 0.8 | 1.1 | 1.0 | 1.1 |

The trailing-smoothed label is largely known at prediction time. Even a perfect forecast of it would earn about 1 bps per trade.

### 3. Model results (test period, 31 Oct – 4 Nov)

Accuracy (chance ≈ 33%) and mean return per trade for the 5% most confident signals, in bps before costs.

| Symbol | Horizon | Acc. naive | Acc. logit | Acc. DeepLOB | bps naive | bps logit | bps DeepLOB |
|---|---|---|---|---|---|---|---|
| BTC | 1 min | 42.1% | 42.2% | **46.2%** | 0.07 | 0.52 | 0.47 |
| BTC | 5 min | 39.3% | 39.3% | **41.8%** | −0.06 | 0.15 | 2.27 |
| ETH | 1 min | 38.4% | 39.5% | **43.7%** | −0.13 | 0.45 | 0.03 |
| ETH | 5 min | 37.5% | 38.6% | **42.0%** | 0.62 | −0.44 | 11.98 |
| SOL | 1 min | 38.4% | 36.8% | **40.5%** | 0.19 | 0.82 | 1.53 |
| SOL | 5 min | **37.2%** | 35.3% | 33.5% | 0.58 | 0.92 | −0.46 |
| XRP | 1 min | **39.0%** | 34.4% | 37.0% | 0.03 | 0.81 | 0.60 |
| XRP | 5 min | **37.6%** | 32.9% | 30.8% | 0.27 | 1.11 | −2.45 |
| DOGE | 1 min | 39.6% | 35.2% | **40.6%** | 0.12 | 0.95 | 0.88 |
| DOGE | 5 min | **38.1%** | 33.1% | 34.1% | 0.55 | 0.97 | 0.52 |

Full results, including macro-F1, hit rates and the top-20% bucket, are in [`reports/model_results.csv`](reports/model_results.csv).

* At 1 minute, DeepLOB is the most accurate model for four of five symbols, but this does not carry over to returns per trade.
* Logistic regression is the most consistent: positive in 9 of 10 configurations, typically 0.5–1.1 bps. That is still well below the 4 bps maker cost.
* At 5 minutes, DeepLOB becomes unstable. On SOL it collapses to a single class; on XRP its confident signals lose money. Neighbouring 5-minute labels overlap almost completely, so 24 training days contain only about 7,000 independent outcomes.

### 4. Robustness check

The per-second averages above overlap. The check therefore keeps only non-overlapping trades: a new trade opens only after the previous one has closed. It reports validation and test side by side (DeepLOB, 5% most confident signals).

| Model | Split | Trades | bps / trade | t-stat | Share long | bps without best 3 |
|---|---|---|---|---|---|---|
| ETH 5 min | validation | 196 | −1.45 | −0.63 | 100% | −2.82 |
| ETH 5 min | test | 118 | 5.71 | 1.92 | 100% | 2.16 |
| BTC 5 min | validation | 267 | −0.37 | −0.29 | 100% | −1.09 |
| BTC 5 min | test | 167 | 1.79 | 1.19 | 100% | 0.55 |
| SOL 1 min | validation | 504 | 0.34 | 0.39 | 100% | −0.08 |
| SOL 1 min | test | 449 | 0.80 | 0.99 | 87% | 0.16 |

None of the apparently profitable configurations is statistically significant, and both 5-minute results turn negative on the validation period. In the 5-minute models the confident signals are all long trades. Their test performance reflects upward drift during the test week, not predictive skill. Full table: [`reports/robustness_check.csv`](reports/robustness_check.csv).

## Conclusion

On one-second Bybit order book data, the models do extract information about future mid-price moves: at a 1-minute horizon, accuracy is clearly above chance and, for most symbols, above simple baselines. That information is worth about 0.5–1.5 bps per trade at best. This is far below what a perfect forecast would earn and below the cost of trading. Higher classification accuracy does not lead to higher returns per trade, and the one result that appears to beat costs disappears under non-overlapping, out-of-period evaluation. Evaluating LOB models on returns after costs, with tests designed to expose drift and overlap, changes the conclusions that accuracy alone would suggest.

## Limitations

* **Short sample.** 24 training days, 6 validation days and 5 test days from a single market regime (October–November 2026). The results may not generalise to other periods or volatility regimes.
* **Simplified execution.** Trades enter and exit at the mid. Spread crossing, slippage, queue position, latency and funding payments are ignored. The maker scenario assumes fills without adverse selection, which flatters any strategy.
* **Fees.** Costs use non-VIP fee levels. Higher VIP tiers lower the hurdle but do not change the conclusions at the observed return levels.
* **Multiple comparisons.** Ten configurations and three confidence levels are evaluated without correction, so isolated positive results are expected by chance.
* **Overlapping outcomes.** Signals one second apart share most of their future window. Only the robustness check uses non-overlapping trades, and only for selected configurations.
* **Limited model search.** One architecture, one random seed and no hyperparameter tuning. DeepLOB is unstable at the 5-minute horizon given the small number of independent samples.
* **Resolution.** One-second sampling discards sub-second order flow, which is where much LOB predictability is concentrated.
* **Holdout not yet evaluated.** 5–18 Nov is reserved for a final out-of-sample test once model choices are fixed.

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

Then run `notebooks/06_train_deeplob.ipynb` on a GPU. A free Kaggle notebook with a T4 is sufficient: upload `data_packed/` as a dataset and attach it as input. DeepLOB takes about 90 seconds per epoch per symbol on one T4.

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
│   └── 06_train_deeplob.ipynb
└── reports/
    ├── edge_by_horizon.png
    ├── edge_report.csv
    ├── label_design_comparison.csv
    ├── model_results.csv
    └── robustness_check.csv
```

## References

* Zhang, Z., Zohren, S. & Roberts, S. (2019). DeepLOB: Deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.
* Briola, A., Bartolucci, S. & Aste, T. (2025). Deep limit order book forecasting: a microstructural guide. *Quantitative Finance*, 25(7), 1101–1131.
* Bybit. Trading fee structure, USDT perpetual contracts (non-VIP: 0.055% taker, 0.020% maker).
