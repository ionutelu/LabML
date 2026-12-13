# L5 – Time Series Analysis: Assignment Requirements

**Course:** Grundlagen des Maschinellen Lernens (Fundamentals of Machine Learning) – L5
**Topic:** Zeitreihenanalyse (Time Series Analysis)
**Handed out:** L5
**Due:** L6

---

## 1. Setup

- [ ] Install the **`statsmodels`** library (needed for ARIMA).
- [ ] Use **`statsmodels.tsa`**, which has many functions for analysing time series (e.g. decomposition, ACF/PACF, stationarity tests, ARIMA/SARIMA).

## 2. Dataset

- [ ] Download the **UCI Metro Interstate Traffic Volume dataset** (linked in the PDF as "UCI Interstate Traffic Dataset").
- It holds several years of hourly traffic data from a US interstate highway.
- Target variable: **traffic volume** (Verkehrsaufkommen).

## 3. Exploratory Data Analysis (EDA)

Do a **short** exploratory data analysis:

- [ ] Make **several plots** of the data.
- [ ] Find and show the **seasonality** (Saisonalität).
- [ ] Find and show the **trend** (Tendenz).
- [ ] Find and show the **noise / residual** (Lärm).
- [ ] Try to **identify anomalies**.
- [ ] Try to **isolate (handle/remove) those anomalies**.

## 4. Models to train and optimize (4 models)

Train **and optimize (tune)** all four of these:

| # | Model | Note |
|---|-------|------|
| 1 | A model from the **ARIMA family** | e.g. ARIMA, SARIMA, SARIMAX |
| 2 | **XGBoost** | |
| 3 | A **CNN** | |
| 4 | An **LSTM _or_ a GRU** | **without convolution** (pure recurrent model). You choose one of the two |

## 5. Prediction task

- [ ] Predict **traffic volume** for these horizons:
  - [ ] **1 hour** ahead
  - [ ] **6 hours** ahead
  - [ ] **24 hours** ahead
- [ ] Test the predictions on **two kinds of day**:
  - [ ] a **working day** (Arbeitstag)
  - [ ] a **non-working day** (arbeitsfreier Tag, i.e. weekend or holiday)

So each model needs results for: 3 horizons × 2 day types = **6 test cases** (24 per model set in total).

## 6. Evaluation

- [ ] Decide **which metrics are relevant** (the assignment asks this as a question, so justify your choice).
- [ ] **Report those metrics** for all models.
- [ ] Make **output plots for all models** (e.g. predicted vs. actual).

## 7. Comparison and discussion

- [ ] **Compare** the results of the four models.
- [ ] **Explain** the results.
- [ ] Describe the **strengths and weaknesses** of each model.

---

## 8. Bonus (optional)

- [ ] Build an **ensemble** of the models.
- [ ] Use **two different types of meta-model** (stacking).
- [ ] **Explain why** you chose those meta-models.
- [ ] **Compare the results** of the two ensembles (and against the single models).

---

## Deliverables checklist (summary)

1. EDA with plots: trend, seasonality, noise, anomalies found and isolated
2. 4 trained and tuned models: ARIMA-family, XGBoost, CNN, LSTM/GRU (no conv)
3. Forecasts for 1h / 6h / 24h, each on a working day and a non-working day
4. Chosen metrics, with justification, reported for every model
5. Output plots for every model
6. Comparison and explanation, with strengths and weaknesses per model
7. *(Bonus)* Ensemble with 2 different meta-models, justified and compared

---

## Notes (my interpretation, not stated in the PDF)

- **Format:** the PDF doesn't say. A Jupyter notebook with code, plots and written explanations is the usual choice.
- **Metrics:** common choices are MAE, RMSE, MAPE/sMAPE and R². MAPE breaks down when traffic is near 0 at night, so sMAPE or MAE is safer to rely on.
- **Anomalies to look for:** gaps and duplicate timestamps in the data, days with near-zero volume, holiday effects and weather events.
- **Seasonality:** expect strong daily (24h) and weekly (168h) cycles. Plan for both in SARIMA (for example, the daily season plus Fourier terms or exogenous variables for the weekly one).
- **Train/test split:** keep it chronological (no shuffling), and use time-series cross-validation (e.g. `TimeSeriesSplit`) for tuning.
