# Multi-horizon PM2.5 forecasting in Isfahan

Code and data for "Similarity-Based Integration of Spatially Sparse Urban Observations for Multi-Horizon PM2.5 Forecasting".

## Files

| File | Purpose |
|---|---|
| `data.csv` | Hourly pollutant records from the 13 Isfahan stations (local time) |
| `IsfMet.csv` | Hourly city-level meteorology (UTC) |
| `data_pipeline.py` | Hourly index, chronological split, gap filling, scaling, DTW station groups |
| `models.py` | DTW-enhanced CNN-GRU and the LSTM, GRU, CNN-LSTM and CNN-GRU baselines |
| `train.py` | Trains one model per forecast lead time and evaluates it on the test period |
| `report.py` | Builds Table 3 and Figures 4-7 from the results |
| `run_colab.ipynb` | Runs everything on a Colab GPU |

## Run

```bash
pip install -r requirements.txt
python train.py --data-dir . --out-dir results
python report.py --results results --out figures
```

Finished runs are skipped, so an interrupted job can simply be restarted. On a recent CPU, `--bf16` roughly halves the training time.

## Method

- **Stations.** Raw stations 1, 2, 5, 6, 8, 9, 12 and 13 are labelled 1-8.
- **Target.** Each output is the measured PM2.5 of its own station at t + H. Filled values are never used as targets.
- **Split.** The hourly record is divided by time into 60% training, 20% validation and 20% test. A sample belongs to the subset that contains its target hour.
- **Missing data.** Readings outside 4-96 µg/m³ are treated as missing. Gaps of up to `--max-gap` hours (default 24) are forward-filled inside each subset. Windows that still contain a missing value are dropped.
- **Scaling and DTW.** Both use the training subset only.
- **Meteorology.** Temperature, wind speed, and the sine and cosine of wind direction. Readings are shifted by 4 h because `IsfMet.csv` is in UTC and Isfahan is at UTC+3:30.
- **Training.** Adam (0.001), batch size 32, MAE loss, He-normal initialization, gradient clipping at 5, and early stopping after 10 epochs without improvement in validation MAE. The best weights are restored before testing.

The baselines share the input window, meteorological branch and training settings. LSTM and GRU read the eight station series directly. CNN-LSTM and CNN-GRU apply the convolution to the target station only.

`Proposed-plain` is the same network without batch normalization and He-normal initialization. Include it when comparing models, because it trains more stably.

## Stored results

`results/` and `figures/` hold a first run on a CPU (bfloat16, seed 42). It covers the proposed model at all nine horizons, persistence, and only part of the baselines. `run_colab.ipynb` trains the full set into `results_gpu/`.
