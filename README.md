# ml-serving-monitoring-pipeline

[![CI](https://github.com/martynawieruszewska/ml-serving-monitoring-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/martynawieruszewska/ml-serving-monitoring-pipeline/actions/workflows/ci.yml)

A production loop for an ML model: **train, serve, monitor, retrain**. Predictions go through a FastAPI service and are logged, a KS test watches incoming data for drift, and a retrained model replaces the live one only if it beats it on data neither of them has seen.

```mermaid
flowchart LR
    A["Train<br/>versioned model"] --> B["Serve<br/>FastAPI"]
    B --> C["Log<br/>SQLite"]
    C --> D["Monitor<br/>KS drift test"]
    D --> E["Retrain<br/>champion vs challenger"]
    E -.->|"promote only if better"| B
```

| Stage | What is in the repo |
|---|---|
| Train | scikit-learn Pipeline, every model saved with a version and metrics, full archive for rollback |
| Serve | `POST /predict`, Pydantic validation, returns probability, label and model version |
| Log | every request stored in SQLite with timestamp, model version, input and output |
| Monitor | two-sample KS test per numeric feature, only on requests from the current model |
| Retrain | challenger trained on old and new data, promoted only if its ROC AUC is at least the champion's |
| Quality | 38 pytest tests, ruff, GitHub Actions on every pull request |

The model is a plain, untuned logistic regression on the Telco Customer Churn dataset (7,043 customers). The data is small on purpose, so the work goes into everything around the model.

## Result: drift does not always mean a worse model

The 1,409 customers held back from training are sent through the API twice: as they are, and with `MonthlyCharges` multiplied by 1.3.

| | Traffic as is | MonthlyCharges x 1.3 |
|---|---|---|
| KS p-value for MonthlyCharges | 0.1912 | < 0.0001 |
| Drift check | no drift | drift found |
| Retraining | not triggered | triggered |
| ROC AUC, current model | | 0.8304 |
| ROC AUC, retrained model | | 0.8297 |
| Outcome | | current model kept |

The test sees the shift clearly, but the live model ranks customers about as well as the retrained one, so it stays. Both models are scored on 353 customers that neither trained on. The 0.0007 gap is noise and should be read as a tie.

## Run it

You need Python 3.13 and the [dataset from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

```bash
git clone https://github.com/martynawieruszewska/ml-serving-monitoring-pipeline.git
cd ml-serving-monitoring-pipeline
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/`, then:

```bash
python -m src.train                                  # train, hold back 20% of customers as "new traffic"
uvicorn src.api:app                                  # start the API, keep this terminal open
```

In a second terminal:

```bash
python -m src.simulate_traffic --drift-factor 1.3    # send the held-back customers, MonthlyCharges x 1.3
python -m src.drift                                  # KS test on the logged requests
python -m src.retrain                                # champion vs challenger
```

Restart the API after a promotion so it loads the new model. If a file is missing, the command stops with one line saying what is missing and which command creates it.

Try a single request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 1,
  "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
  "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85, "TotalCharges": 29.85}'
```

```json
{"churn_probability": 0.6201, "churn": true, "model_version": "20261201T193415Z"}
```

Invalid input, for example `"Contract": "Weekly"`, gets a 422 before it reaches the model. Interactive docs are at `http://127.0.0.1:8000/docs`.

## Limitations

- Labels of the simulated traffic are known upfront. In a real system they arrive weeks later.
- The KS test is very sensitive at these sample sizes: a 5% shift in `MonthlyCharges` already gives p below 1e-12. That is why retraining is gated by the champion and challenger comparison.
- Only the three numeric features are monitored.
- The comparison set has 353 customers and no minimum margin, so tiny ROC AUC differences decide the outcome.
- It runs locally: no Docker image, no hosting, no scheduler. The API needs a restart after a promotion.

<details>
<summary>Design decisions</summary>

- **Cleaning lives inside the Pipeline**, so the API and the training script prepare data in exactly the same way.
- **Every prediction carries the model version.** After a retrain, drift is checked only on requests from the new model, so old traffic cannot trigger the same retrain again.
- **At least 200 logged requests** are needed before the KS test runs, because a test on a handful of rows says very little.
- **The comparison set stays out of training.** The challenger never trains on the customers it is judged on.
- **The training file is updated only when the challenger wins.** It is the reference for drift, so it has to describe the model that is live.

</details>

<details>
<summary>Project structure</summary>

```
src/
  config.py            paths and thresholds
  preprocessing.py     cleaning and the scikit-learn Pipeline
  train.py             split, train, save
  evaluation.py        metrics shared by train and retrain
  model_store.py       versioned models, metrics and archive
  schemas.py           Pydantic model of one customer
  api.py               FastAPI app
  db.py                SQLite prediction log
  simulate_traffic.py  sends held-back customers to the API
  drift.py             KS test on logged inputs
  retrain.py           champion vs challenger
  checks.py            clear error when a required file is missing
tests/                 38 pytest tests
notebooks/01_eda.ipynb exploratory analysis
.github/workflows/     CI: ruff check, ruff format --check, pytest
```

`data/` and `models/` are created when you run the pipeline and are not in the repository.

</details>

Data: Telco Customer Churn, a sample dataset originally published by IBM, from Kaggle.
