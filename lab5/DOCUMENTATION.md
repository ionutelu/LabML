# Lab 5 — Documentation

What we did for Lab 5, the decisions we made and why. Update this file whenever something changes.

- Requirements: [L5_Assignment_Requirements.md](L5_Assignment_Requirements.md)
- File overview and run order: [README.md](README.md)

---

## 1. Task

Forecast hourly **traffic volume** on I-94 (Metro Interstate Traffic Volume, UCI) **1 h, 6 h and 24 h ahead**, on a **working day** and a
**non-working day**, with four tuned models (ARIMA family, XGBoost, CNN, LSTM/GRU). The EDA beforehand has to show trend, seasonality and noise,
and identify and isolate anomalies.

## 2. Setup

| Step | Decision | Why |
|---|---|---|
| Library | `statsmodels` 0.15.0 added with `poetry add` | Required by the assignment (ARIMA). `statsmodels.tsa` also gives MSTL, ACF/PACF and ADF/KPSS for the EDA |
| Dataset | `lab5/data/Metro_Interstate_Traffic_Volume.csv` (48 204 rows, 2012-10-02 → 2018-09-30) | CSVs are git-ignored → every team member downloads it |
| Shared code | `common.py` | Loading/cleaning is done once, the same way, for every notebook |

## 3. Exploratory data analysis (`01_eda.ipynb`)

### 3.1 Data quality and the modelling period

| Finding | Decision | Why |
|---|---|---|
| 13 074 rows share a timestamp (one row per weather condition); traffic value identical | Keep one row per hour → 40 575 hours | Copies are not extra observations |
| 22.8 % of hours missing overall, including a **10-month hole** (2014-08 → 2015-06) and multi-day gaps in 2015 | **Modelling period 2016-01-01 → 2018-09-30** (24 096 h, 4.2 % missing, longest gap 9 h; 861 of the 1012 missing hours are scattered single hours in Jan–Apr 2016) | Models need a regular hourly grid; 2.75 years still covers 2 summers/winters and ~143 weeks |
| Missing hours (mostly single hours) | Linear interpolation; `was_missing` and `gap_len` stored | Short gaps are bridged well; long ones are handled in 3.4 |
| `temp = 0 K` (10 rows), `rain_1h = 9831 mm` (1 row) | Set to NaN → interpolated / 0 | Physically impossible sensor values |
| `snow_1h` almost always 0 | Use `weather_main == "Snow"` as the snow indicator | The amount column is useless |
| Holiday name only on the midnight row; pandas reads `"None"` as NaN | Read with `keep_default_na=False`; holiday = labelled dates ∪ US federal calendar, applied to the **whole day**; `is_workday = not (weekend or holiday)`. **"State Fair" excluded** (26 holiday days remain) | Otherwise holidays vanish when the midnight hour is missing; the assignment's day types need the flag |

### 3.2 Seasonality, trend, noise

Decomposition: **MSTL** with periods 24 and 168, `robust=True` (STL/`seasonal_decompose` only allow one period; robust weights keep anomalies in the residual).

| Component | Result |
|---|---|
| Daily (24 h) | Dominant: −3300 … +3000 veh/h, strength 0.96. Workdays have two peaks (~7 h and ~16–17 h, ~6200 veh/h); weekends one midday hump |
| Weekly (168 h) | Strength 0.82. Separates Mon–Fri from Sat/Sun (−4300 on weekend mornings). Holidays look like weekends (7 h: workday 6200, holiday 2700, weekend 1650) |
| Yearly | Weak: workday medians 84–90 k vehicles/day (±4 %), July dip, winters most variable |
| Trend | Essentially flat: 365-day mean 3230–3380 veh/h; yearly means 3247 / 3374 / 3319; strength 0.16 |
| Noise (residual) | std 422, but MAD-sigma only 103 → heavy-tailed (kurtosis 38), skewed toward drops; autocorrelated for several hours (lag-1 ≈ 0.75) with a bump at 24 h; larger in daytime |
| ACF | Peaks every 24 h; largest at 168 (0.94) and 336 → the same hour last week beats yesterday's |

### 3.3 Anomaly detection

| Level | Rule | Result |
|---|---|---|
| Day | Robust z-score (median/MAD) of the daily sum of the MSTL residual, \|z\| > 5 | **44 days**: 22 holiday-related, 18 snow (≥ 3 snow hours), 3 unexplained (incl. the near-zero outage 2016-07-23/24), 1 missing-data artefact |
| Hour | observed < 35 % of expected while expected > 1000 veh/h | 123 hours (114 inside flagged days, 9 outside: short closures/dropouts) |
| (rejected) | Hourly \|robust z\| > 5 | 2084 hours, mostly ordinary rush-hour variability → too noisy |

### 3.4 Anomaly isolation

Two target columns in `processed_data/traffic_hourly_clean.csv`:

- `traffic_volume`: observed (short gaps interpolated). **All evaluation uses this column.**
- `traffic_clean`: training target, with the anomalies below replaced by the MSTL expected value (trend + both seasonal components).

| Type | Treatment | Why |
|---|---|---|
| Gap ≥ 4 h | replaced | a straight line through a missing rush hour is wrong |
| Holiday-related days | **kept**, flagged | real and predictable from the calendar; needed for the non-working-day test |
| Snow days | replaced | weather is not known at prediction time → would look like random drops to the model |
| Unexplained / missing-data days | replaced | outage or closure, not traffic behaviour |
| Hourly drops | replaced | closure or sensor dropout |

637 hours replaced (2.6 %). All flags (`anomaly_day`, `anomaly_cause`, `hour_drop`, `replaced`, `expected`) are stored, so a model can decide differently.
The decomposition uses the whole period; that is acceptable for cleaning *training* targets because test scores are never computed on `traffic_clean`.

### 3.5 Implications for the models

- Key inputs: lags 1–3 h, same hour 24 h and 168 h earlier, hour of day, weekday, holiday flag.
- ARIMA family: stationarity tests (ADF/KPSS) and PACF go in the ARIMA notebook (taken out of the EDA to keep it short). A first check: ADF p ≈ 0, KPSS p = 0.07 → stationary around a seasonal profile. Seasonality must be explicit; s = 168 is too expensive for SARIMA → s = 24 plus Fourier/calendar regressors (SARIMAX) is the likely route.
- Metrics: volume is near 0 at night → MAPE unreliable; prefer MAE, RMSE, sMAPE.

## 4. Evaluation setup (shared by all models, in `common.py`)

| Item | Decision | Why |
|---|---|---|
| Split | Train 2016-01-01 → 2018-06-30 (912 days) · Validation 2018-07 (31 days) · Test 2018-08-01 → 2018-09-30 (61 days) | Chronological, no shuffling. Validation for tuning/early stopping; after tuning, refit on train + validation; test used once |
| Targets | Training on `traffic_clean`; validation and test inputs and scores on observed `traffic_volume` | Anomalies should not shape the model, but the score must reflect reality |
| Forecast protocol | For each hour *t* of a test day and *h* ∈ {1, 6, 24}: forecast from data observed up to *t − h* → 24 forecasts per day and horizon; no refitting during the test | Same information for every model; matches how the forecast would be used |
| Test days | **Workday: Wed 2018-09-26** · **Non-workday: Sun 2018-09-16** · extra stress test: **Labor Day, Mon 2018-09-03** | Normal days per the EDA (no anomaly, no missing hours, little rain); Labor Day tests whether a model uses the calendar |
| Robustness | Metrics also over the whole test period, split into workdays (42 days) / non-workdays (19 days) | One day = 24 points, so a single day's score is noisy |
| Metrics | **MAE** (main), **RMSE**, **WAPE** = Σ\|e\| / Σ y | MAE is interpretable in veh/h; RMSE punishes missed rush hours; WAPE is a relative error that stays stable at night |
| Not used | MAPE, sMAPE, R² | 11 % of test hours < 500 veh/h → MAPE explodes, sMAPE is unstable and asymmetric; R² over one day ≈ 0.95+ for any model (dominated by the day/night swing) |
| Baseline | Seasonal naive: same hour last week (lag 168) | Best simple rule according to the ACF; valid for all horizons ≤ 168 h |

Baseline results (seasonal naive, lag 168, identical for all three horizons):

| | MAE | RMSE | WAPE |
|---|---|---|---|
| Workday 2018-09-26 | 158 | 245 | 4.3 % |
| Non-workday 2018-09-16 | 204 | 310 | 8.3 % |
| Labor Day 2018-09-03 | 1284 | 1942 | 55.3 % |
| Test period, workdays | 206 | 416 | 5.6 % |
| Test period, non-workdays | 282 | 545 | 10.3 % |

The baseline fails on Labor Day because it copies the previous Monday's rush hour. A model has to use the holiday flag to do better.

## 5. Model 1 — SARIMAX (`02_sarimax.ipynb`)

**Model:** regression with SARIMA errors on log traffic: `log1p(y) = c + β·profile(hour of week) + u`, `u ~ ARMA(p,q)(P,Q)₂₄`.

| Decision | Why |
|---|---|
| Weekly + daily shape through **one exogenous column `profile`**: the mean of log traffic for each of the 168 hours of the week (training data), **holidays mapped to Sunday** | SARIMA allows one seasonal period; s = 168 is infeasible. A prototype with 10 weekly Fourier pairs gave MAE 270–560 (worse than the baseline): the sharp rush hours would need 40+ pairs. The profile needs no extra parameters, and the holiday mapping uses the EDA finding |
| **d = D = 0** | ADF p ≈ 0 (no unit root); KPSS p = 0.01 reacts to slow level drift in 21 000 points. Seasonal differencing (D = 1) was numerically unstable in the prototype (LU errors, absurd AIC) |
| Scale | Fit in thousands of veh/h or log: raw values in the thousands crashed the optimiser |
| Forecasting | Parameters fixed after fitting; at each origin `apply(refit=False)` filters the last 2 weeks of **observed** data, then forecasts 24 steps |
| Tuning | Stage A: transform (none/log) × window (8/26/52 weeks) with (2,0,1)(1,0,1)₂₄; stage B: (p,q) ∈ {(1,0),(2,1),(3,2)} × seasonal ∈ {none, (1,0,0), (1,0,1)}. Criterion: mean validation MAE over the 3 horizons (July, all 744 hours). 14 fits, 7.4 min |
| **Selected** | **log, SARIMAX(1,0,0)(1,0,1)₂₄, 26 weeks.** Validation MAE 130 / 200 / 203 (baseline 327). 8 weeks too short; 26 ≈ 52 weeks; the seasonal MA term matters most; AR(1) as the PACF suggested |
| Final fit | Refit on the 26 weeks up to 2018-07-31 (train + val), profile recomputed on train + val |

Coefficients: β = 1.02, `ar.L1` = 0.70 (a deviation halves in ~2 h), `ar.S.L24` = 0.96 / `ma.S.L24` = −0.92 (nearly cancel: only persistent level shifts carry over to the next day).
Residuals: heavy tails, Ljung-Box rejects at lags 1/24/168 (small leftover correlations, e.g. −0.15 at lags 4–5).

**Test results (MAE, veh/h; baseline in brackets):**

| | 1 h | 6 h | 24 h |
|---|---|---|---|
| Workday Wed 2018-09-26 | 138 (158) | 158 (158) | 144 (158) |
| Non-workday Sun 2018-09-16 | 179 (204) | 192 (204) | 199 (204) |
| Labor Day 2018-09-03 (extra) | 110 (1284) | 171 (1284) | 192 (1284) |
| Test period, workdays | 124 (206) | 151 (206) | 148 (206) |
| Test period, non-workdays | 138 (282) | 219 (282) | 215 (282) |

Strengths: interpretable (5 coefficients), strong at 1 h, little data, calendar-aware via the profile (Labor Day).
Weaknesses: linear, one seasonal period (weekly cycle had to be supplied externally), 6 h/24 h fall back to the profile, slow fitting, heavy-tailed residuals (sudden drops neither predicted nor modelled).

## 6. Model 2 — XGBoost (`03_xgboost.ipynb`)

| Decision | Why |
|---|---|
| **Direct strategy:** one model per horizon (1 / 6 / 24 h); every feature known at *o = t − h* | Recursive forecasting compounds errors; one model with the horizon as a feature mixes three tasks |
| **Residual design:** target = actual − weekly profile (holiday → Sunday); lags as deviations from the profile; forecast = profile + prediction | The first, raw-value design (target = traffic, lags = traffic values) predicted a rush hour on holidays, because `y_t-168` holds last week's rush and holidays are rare (24 days in training). See below for how this was found |
| Features | calendar of the target hour (`hour`, `dayofweek`, `is_holiday`, `is_weekend`, `near_holiday`), `profile`, `dev_o-0..2`, `dev_mean3`, `dev_mean24`, `dev_t-24` (h < 24), `dev_t-168` |
| **Weather dropped** (ablation) | Weather at forecast time changed the mean validation MAE by 0.0 % (rule: keep only if > 1 % better). The current deviation already reflects the weather |
| Tuning | Optuna TPE, 40 trials per horizon, objective = validation MAE (July), trees by early stopping (patience 100). ≈ 3 min |
| Selected | All horizons: absolute-error objective, depth 9–10, `min_child_weight` 17–20, learning rate 0.015–0.025, ~440–510 trees. Validation MAE 119 / 160 / 169 (defaults: 125 / 167 / 178) |
| Final fit | Refit on train + validation with the tuned parameters and tree counts; profile recomputed on train + validation |

**How the residual design was found (transparency):** the raw design's average validation MAE looked fine (129 / 178 / 187), and we only checked the average. Its failure on **4 July** (validation MAE 386 / 1067 / 1263) was noticed only after the **test** run showed the same failure on Labor Day (MAE 326 / 697 / 765). We then compared both designs **on validation only**: the residual design was better at every horizon, on 4 July (347 / 923 / 986) and on the other July days. The test set was evaluated again only after that. Lesson for the next models: check validation errors per day type, not only the average.

**Test results (MAE, veh/h; SARIMAX in brackets):**

| | 1 h | 6 h | 24 h |
|---|---|---|---|
| Workday Wed 2018-09-26 | 148 (138) | 169 (158) | 157 (144) |
| Non-workday Sun 2018-09-16 | 172 (179) | 182 (192) | 187 (199) |
| Labor Day 2018-09-03 (extra) | 144 (110) | 401 (171) | 342 (192) |
| Test period, workdays | **121** (124) | **143** (151) | **142** (148) |
| Test period, non-workdays | **129** (138) | **203** (219) | **196** (215) |

Feature importance: 1 h dominated by `dev_o-0` (~45 % of gain); 6 h / 24 h spread over `dev_t-168`, `dev_t-24` and the holiday flags.
Labor Day: the morning is over-predicted (≈ 2900 vs. 1500 at 7 h). In the training data, holidays average ~2700 veh/h at 7 h vs. ~1650 on Sundays (partial holidays such as MLK Day), and the trees learned this average correction.

Strengths: best over the whole test period (largest gain at 6 h / 24 h), non-linear interactions, fast to train and tune, interpretable via feature importance.
Weaknesses: depends entirely on hand-made features (the raw design failed), rare situations such as individual holidays, three separate models, no extrapolation beyond seen deviations.

## 7. Model 3 — CNN (`04_cnn.ipynb`, shared code in `nn_common.py`)

| Decision | Why |
|---|---|
| `torch` 2.15 added with Poetry; training on the Apple GPU (MPS) | ~4.5× faster than the CPU (1.5 s vs. 6.9 s per epoch); no GPU colleague needed |
| **Residual design** (target = deviation from the weekly profile, scaled by its std 417 veh/h) | lesson from XGBoost |
| **One network, 24 outputs** (t+1 … t+24), read h = 1 / 6 / 24 | one training, consistent curve; contrast with XGBoost's 3 models |
| Inputs | past window × 5 channels (deviation, profile, hour sin/cos, non-workday); known future: profile, `is_holiday`, `near_holiday` of the 24 target hours; **shortcut**: the last 3 deviations straight into the dense head |
| Architecture | [Conv1d → ReLU → MaxPool(2)] × n → flatten → concat future → Dense → ReLU → Dropout → Dense(24). Pure CNN |
| Training | L1 loss, Adam, early stopping on observed validation loss (patience 10, max 100 epochs) |
| Tuning | Optuna TPE, 30 trials, median pruner (from epoch 5): window 72/168/336, layers 2–3, filters 16/32/64, kernel 3/5/7, dense 32/64/128, dropout 0–0.3, lr 1e-4–3e-3, batch 64/128/256, shortcut on/off. 23 complete, 7 pruned |
| **Selected** | window 168, 2 layers, 64 filters, kernel 3, dense 128, dropout 0.10, lr 1.1e-3, batch 64, shortcut on (~370 000 parameters) |
| Seeds and final fit | 3 seeds on validation: 133 / 166 / 176 (average). Final: retrained on train + validation for 3 epochs (median best epoch), average of 3 seeds |
| Caching | MPS training is not bit-reproducible → tuning, seed runs and test predictions cached in `results/cnn_*` |

Findings: window 168 clearly best (72 misses last week's same hour, 336 overfits); every top trial uses the shortcut and batch 64. Seed noise (6–8 veh/h) is as large as the differences between top trials, and the tuning winner did not reproduce exactly. Validation loss is lowest after 2–5 epochs → overfits quickly. Per day type on validation: workdays 122 / 134 / 142, weekends 128 / 173 / 197, holiday (4 July) 422 / 774 / 714.

**Test results (MAE, veh/h):**

| | CNN | XGBoost | SARIMAX |
|---|---|---|---|
| Workday Wed 09-26 (1 / 6 / 24 h) | 145 / 161 / 166 | 148 / 169 / 157 | 138 / 158 / 144 |
| Non-workday Sun 09-16 | 176 / 222 / 213 | 172 / 182 / 187 | 179 / 192 / 199 |
| Labor Day (extra) | 306 / 596 / 450 | 144 / 401 / 342 | 110 / 171 / 192 |
| Test period, workdays | 130 / 145 / 143 | **121 / 143 / 142** | 124 / 151 / 148 |
| Test period, non-workdays | 152 / 210 / 209 | **129 / 203 / 196** | 138 / 219 / 215 |

Strengths: learns patterns from the raw window (no hand-made lags), one network for all horizons, ≈ XGBoost at 6 h / 24 h on workdays, fast.
Weaknesses: overfits quickly (370k parameters, 21.7k samples), seed-dependent and not bit-reproducible, weakest at 1 h and on holidays (Labor Day morning over-predicted, as with XGBoost but stronger), not interpretable, longest tuning so far (≈ 12 min).

## 8. Model 4 — LSTM / GRU (`05_lstm_gru.ipynb`)

| Decision | Why |
|---|---|
| **Cell type tuned** (LSTM vs. GRU) | the assignment allows either; a data-based choice instead of a guess |
| Same inputs, outputs, loss, training loop, seed averaging and caching as the CNN (`nn_common.py`) | a fair comparison of the two networks; only the network differs |
| Architecture | LSTM/GRU (1–2 layers) → last hidden state → concat known future (+ optional shortcut) → Dense → ReLU → Dropout → Dense(24). **No convolution** |
| Gradient clipping (norm 1.0) | standard for back-propagation through many time steps (added to `nn_common.train_model` as an option; the CNN does not use it) |
| Tuning | Optuna TPE, 30 trials, median pruner: cell, window 72/168, layers 1–2, hidden 32/64/128, dense 32/64/128, dropout 0–0.3, lr 1e-4–3e-3, batch 64/128/256, shortcut. 20 complete, 10 pruned, ≈ 35 min |
| **Selected** | **LSTM**, window 72, 1 layer, hidden 64, dense 128, dropout 0.07, lr 9.8e-4, batch 64, no shortcut (~39 000 parameters) |
| Seeds and final fit | 3 seeds on validation: 134 / 178 / 180 (average). Final: retrained on train + validation for 7 epochs, average of 3 seeds |

Findings:
- **LSTM vs. GRU:** best run 162 vs. 169, median 168 vs. 172. The comparison is unbalanced (TPE concentrated on LSTM: 16 vs. 4 completed runs). On MPS the LSTM is also ~2.5× faster per epoch than the GRU.
- **Window:** all 8 best trials use **72 h**; 168 h runs reached only 170–179. The LSTM cannot exploit a full week, so it misses last week's same hour.
- **Shortcut** off in 7 of 8 best trials: the last hidden state already emphasises the latest hours.
- Validation per day type: workdays 120 / 137 / 137 (best network), weekends 130 / 196 / 199, holiday 456 / 869 / 915. Noisy validation loss, best after 6–10 epochs.

**Test results (MAE, veh/h; 1 / 6 / 24 h):**

| | LSTM | CNN | XGBoost | SARIMAX |
|---|---|---|---|---|
| Workday Wed 09-26 | 142 / 173 / 153 | 145 / 161 / 166 | 148 / 169 / 157 | 138 / 158 / 144 |
| Non-workday Sun 09-16 | 177 / 222 / 233 | 176 / 222 / 213 | 172 / 182 / 187 | 179 / 192 / 199 |
| Labor Day (extra) | 369 / 685 / 601 | 306 / 596 / 450 | 144 / 401 / 342 | 110 / 171 / 192 |
| Test period, workdays | 132 / 161 / 150 | 130 / 145 / 143 | **121 / 143 / 142** | 124 / 151 / 148 |
| Test period, non-workdays | 160 / 244 / 231 | 152 / 210 / 209 | **129 / 203 / 196** | 138 / 219 / 215 |

The LSTM is the weakest of the four models (still far better than the baseline: 206 / 282). It is weakest on non-workdays at 6 h / 24 h (the 72 h window lacks last week) and on Labor Day. The expectation "better than the CNN at 1 h" was not confirmed.
Strengths: built for sequences, no hand-made lags, small (~39k parameters), best network on validation workdays.
Weaknesses: cannot exploit long windows, slow (≈ 35 min tuning), unstable (noisy validation loss, seed spread up to 17 veh/h), weakest on holidays, not interpretable, cell-type comparison not fully controlled.

## 9. Comparison (`06_comparison.ipynb`)

Reads only the saved test forecasts of the four models (`results/*_predictions.csv`); nothing is trained.

**Metrics and why:**
- **MAE** is the main metric: in veh/h, easy to explain, robust to heavy tails, and the loss the models were tuned on.
- **RMSE** shows the big misses.
- **WAPE** gives a relative error that stays stable at night.
- **MAPE and sMAPE** were rejected. Hours below 500 veh/h are 11 % of the test hours and carry 2 % of the absolute error, but 17 % of the percentage error (about 8× over-weighted). Over the whole period 41 hours have < 50 veh/h and the minimum is 0, where MAPE is undefined.
- **R²** was rejected: it is dominated by the daily cycle.

**Results (test MAE, 1 / 6 / 24 h):** see the table in section 8.
- **XGBoost** is best in all 6 robust rows (test-period workdays and non-workdays × 3 horizons).
- **CNN** is close at 6/24 h on workdays.
- **SARIMAX** is close at 1 h and best on Labor Day by far (110 / 171 / 192).
- **LSTM** is last.
- All models beat the baseline by 20–55 %.
- Overall RMSE/MAE ≈ 1.5–1.6 (heavy tails). At 6/24 h, non-workdays are about twice as hard in WAPE (7–9 % vs. 4 %).

**Plots:**
- grouped MAE bars per day type;
- MAE by hour of day: peaks at the rush hours and 21–23 h on workdays, at 6–10 h on non-workdays;
- the 3 × 3 test-day grid with all models: the learned models forecast a morning peak on Labor Day that never comes;
- daily MAE and days won. Of 61 days, XGBoost wins most at 1 h (24) and 24 h (27), the CNN at 6 h (27).

**Diebold–Mariano test** (absolute loss, HAC 24 lags) vs. XGBoost:
- LSTM and the baseline are significantly worse at every horizon.
- SARIMAX is worse at 1 h and 24 h (p 0.01 / 0.03) and borderline at 6 h (0.07).
- The CNN is worse only at 1 h. At 6 h / 24 h it cannot be told apart from XGBoost (p 0.42 / 0.10).

**Explanation:**
- The weekly profile does most of the work. The remaining deviation is short-lived (AR(1) = 0.7), so the models that use the latest deviation directly win at 1 h.
- At 6/24 h, the explicit `dev_t-24` / `dev_t-168` features give XGBoost the edge over the LSTM (72 h window).
- Holidays separate the models: there are only 24 training holidays, the flexible models learn their busy average morning, and the rigid SARIMAX follows the Sunday profile.

**Recommendation:** XGBoost as the main model, with a holiday rule (SARIMAX or the Sunday profile on holidays). The strengths/weaknesses table is in the notebook.

## 10. Bonus — stacking ensemble (`07_ensemble.ipynb`)

| Decision | Why |
|---|---|
| **Meta-training data = July forecasts of base models trained on train only** (`results/*_val_predictions.csv`, saved by 02–05) | forecasts on data the base models had not seen; training a meta-model on in-sample forecasts would leak. SARIMAX and XGBoost: an extra cell refits the selected configuration on train and forecasts July. CNN and LSTM: the existing 3-seed validation average (no retraining) |
| Test = meta-models applied unchanged to the test forecasts of the final base models | the same protocol as for every other model |
| **Meta-model 1: linear stacking.** Per horizon, weights ≥ 0 that sum to 1, minimising MAE (an LP with `scipy.optimize.linprog`) | only 744 rows per horizon and base forecasts correlated at ~0.9, so an unconstrained regression would be unstable. The convex weights cannot extrapolate and are readable; MAE matches the metric |
| **Meta-model 2: gradient boosting** (`HistGradientBoostingRegressor`, absolute-error loss) on *actual − simple average*. Features: horizon, hour, non_workday, is_holiday, near_holiday, each model's disagreement with the average | learns a context-dependent correction ("whom to trust when"); when it learns nothing, it falls back to the average |
| Hyperparameters of meta-model 2: CV over 4 blocks of July (~8 days each); grid depth 2–3 × trees 50/100/200 × leaf 20/50/100 | the test set is never used for choices. Selected: depth 3, 200 trees, leaf 50 (CV MAE 150.1; the whole grid lies within 150–153) |
| Reference: the simple average of the four models | no parameters, a standard strong baseline for ensembles |
| Caveat | XGBoost's tree count and the networks' early-stopping epochs were chosen on July, so their July forecasts are slightly optimistic, and the meta-models may trust them a little too much |

Findings:
- **Diversity is low:** test error correlations are 0.83–0.94, so the possible gain is a few percent.
- **Linear weights** (1 / 6 / 24 h): XGBoost 0.73 / 0.64 / 0.66, CNN 0.19 / 0.29 / 0.22, LSTM 0.08 / 0.07 / 0.11, **SARIMAX 0** (also without 4 July). A fixed weight cannot say "trust SARIMAX on holidays".
- **Boosting learned the holiday weakness:** a −400 veh/h average correction on the holiday (−300 to −700 at every hour until 19 h), −80 to −90 next to holidays at 6/24 h, and ±100 by hour on normal days. This comes from a single training holiday (4 July).
- July CV MAE (all horizons): linear 148.2, XGBoost 149.3, boosting 150.1, average 151.5.

**Test results (MAE, 1 / 6 / 24 h):**

| | XGBoost | SARIMAX | average | linear | boosting |
|---|---|---|---|---|---|
| Workday Wed 09-26 | 148 / 169 / 157 | 138 / 158 / 144 | 136 / 157 / 148 | 144 / 162 / 153 | 134 / 157 / 151 |
| Non-workday Sun 09-16 | 172 / 182 / 187 | 179 / 192 / 199 | 167 / 189 / 197 | 165 / 184 / 187 | 166 / **173 / 167** |
| Labor Day (extra) | 144 / 401 / 342 | **110 / 171 / 192** | 217 / 434 / 389 | 182 / 456 / 387 | 259 / 337 / 237 |
| Test period, workdays | 121 / 143 / 142 | 124 / 151 / 148 | 121 / 144 / 140 | 121 / 141 / 140 | 121 / 143 / 141 |
| Test period, non-workdays | 129 / 203 / 196 | 138 / 219 / 215 | 135 / 207 / 205 | 130 / 200 / 198 | 143 / 200 / **190** |

- **Linear:** ≈ XGBoost over the test period (≤ 3 veh/h better, not significant: DM p ≥ 0.09); worse on Labor Day.
- **Boosting:** the best of all models on non-workdays at 24 h and on the test Sunday at 6/24 h. On Labor Day, the holiday rule transferred at 6/24 h (average 434 → 337, 389 → 237) but overcorrects at 1 h (217 → 259) and at night. Not significant overall (1 h borderline worse, p = 0.06).
- **Conclusion:** stacking gives at most a few percent, because the base errors are correlated at ~0.9. The context-dependent meta-model rediscovered the holiday over-prediction on its own, but one training holiday is not enough to make that rule reliable. More holidays in the meta-training data (rolling-origin out-of-sample forecasts over several years) would be the next step.

## 11. Requirements checklist

- [x] Setup: `statsmodels` installed, `statsmodels.tsa` used
- [x] Dataset downloaded
- [x] EDA: several plots, seasonality, trend, noise, anomalies identified and isolated
- [x] ARIMA-family model (SARIMAX, tuned)
- [x] XGBoost (direct, 3 models, Optuna-tuned)
- [x] CNN (one network, 24 outputs, Optuna-tuned, 3-seed average)
- [x] LSTM / GRU (no convolution): cell type tuned → LSTM
- [x] Forecasts 1 h / 6 h / 24 h × workday / non-workday (+ Labor Day), for every model (02–05) and side by side (06)
- [x] Metrics (justified, incl. the MAPE demonstration) + output plots for all models (02–06)
- [x] Comparison, explanation, strengths and weaknesses, significance test (06)
- [x] Bonus: ensemble with 2 meta-model types (linear stacking + gradient boosting), justified and compared (07)

## 12. Decision log

| Date | Decision |
|---|---|
| 2026-12-12 | Comparison and bonus done together. Each model notebook saves its July forecasts (base models trained on train only) for the meta-models. Meta-models: convex MAE-weighted linear stacking + gradient boosting on the residual of the simple average; meta-model hyperparameters by CV inside July |
| 2026-12-12 | "State Fair" removed from the holidays (normal workday traffic: 2018-08-23 was +2 % vs. expected) |
| 2026-12-12 | Evaluation setup agreed: split train ≤ 2018-06 / val 2018-07 / test 2018-08→09; test days Wed 09-26, Sun 09-16, Labor Day 09-03 as extra; metrics MAE, RMSE, WAPE; baseline lag 168 |
| 2026-12-12 | Model 1 (ARIMA family): SARIMAX with s = 24 (s = 168 too expensive). Planned weekly Fourier terms replaced by a weekly-profile regressor (holidays → Sunday) after the prototype: 10 Fourier pairs were worse than the baseline, D = 1 numerically unstable. Selected log SARIMAX(1,0,0)(1,0,1)₂₄ on 26 weeks |
| 2026-12-12 | LSTM/GRU: cell type tuned (LSTM selected, unbalanced comparison noted); gradient clipping 1.0; `.gitignore` exception `!lab5/results/*.csv` so cached results are committed |
| 2026-12-12 | CNN: `torch` added; one network with 24 outputs; residual design; shortcut tuned (kept); final = 3-seed average; results cached because MPS is not bit-reproducible |
| 2026-12-12 | XGBoost: direct strategy with 3 models; weather decided by ablation (dropped, 0.0 %). Raw-value design replaced by the residual design after the holiday failure (selected on validation, see section 6) |
| 2026-12-12 | EDA notebook shortened for the presentation (29 cells): kept all assignment items, removed stationarity tests, PACF, extra distribution/monthly/weather plots |
| 2026-12-12 | statsmodels via Poetry; modelling period 2016-01 → 2018-09; robust MSTL (24, 168); day-level anomaly rule \|z\| > 5; holidays kept, other anomalies replaced in `traffic_clean`; evaluation on observed values |
