import os
import pickle

import pandas as pd
from fastapi import FastAPI
from pydantic import create_model

app = FastAPI()

MODEL_PATH = os.getenv("MODEL_PATH", "model/cox_model.pkl")
DATA_PATH = os.getenv("DATA_PATH", "dataset/telecom_churn.csv")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.params_.index)
df = pd.read_csv(DATA_PATH)
background_data = df[FEATURES]

# Request schema is built from the trained model's features, so retraining on a
# different feature set needs no code changes. Integer columns stay int-validated.
Customer = create_model(
    "Customer",
    **{
        f: (int if pd.api.types.is_integer_dtype(df[f]) else float, ...)
        for f in FEATURES
    },
)

# Cox PH is linear in log-hazard: log h(t|x) = log h0(t) + beta . x.
# For a linear model, exact SHAP values are closed-form:
#   phi_j = beta_j * (x_j - E[x_j])
# with base value E[log partial hazard] over the background data.
BETA = model.params_
BACKGROUND_MEAN = background_data.mean()
BASE_VALUE = float(model.predict_log_partial_hazard(background_data).mean())


@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])[FEATURES]
    survival = model.predict_survival_function(data)
    times = survival.index.tolist()
    probs = survival.iloc[:, 0].tolist()

    return {"times": times, "survival_probabilities": probs}


@app.get("/features")
def get_features():
    return {"features": FEATURES}


@app.get("/feature_metadata")
def get_feature_metadata():
    metadata = {}
    for feature in FEATURES:
        if df[feature].nunique() == 2:
            metadata[feature] = {"type": "binary"}
        elif pd.api.types.is_integer_dtype(df[feature]):
            metadata[feature] = {"type": "integer"}
        else:
            metadata[feature] = {"type": "float"}
    return metadata


@app.post("/explain")
def explain(customer: Customer):
    x = pd.Series(customer.model_dump())[FEATURES]
    shap_values = BETA * (x - BACKGROUND_MEAN)
    return {
        "features": FEATURES,
        "shap_values": shap_values.tolist(),
        "base_value": BASE_VALUE,
    }
