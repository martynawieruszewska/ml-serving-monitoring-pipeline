import pandas as pd
from fastapi import FastAPI

from src.config import THRESHOLD
from src.db import init_db, log_prediction
from src.model_store import load_model
from src.schemas import CustomerFeatures

model, model_version = load_model()
app = FastAPI(title="ml-serving-monitoring-pipeline")
init_db()


@app.post("/predict")
def predict(features: CustomerFeatures):
    data = features.model_dump()
    df = pd.DataFrame([data])
    proba = float(model.predict_proba(df)[0, 1])
    churn = proba >= THRESHOLD
    log_prediction(data, proba, churn, model_version)
    return {"churn_probability": round(proba, 4), "churn": churn, "model_version": model_version}
