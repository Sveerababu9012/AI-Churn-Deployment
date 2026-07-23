import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = "model/churn_model.pkl"
SCALER_PATH = "model/scaler.pkl"


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a telecom customer is likely to churn.",
    version="1.0.0",
)


class ChurnRequest(BaseModel):
    tenure: int = Field(ge=0, description="Number of months as a customer")
    monthly_charges: float = Field(ge=0)
    total_charges: float = Field(ge=0)
    contract_type: int = Field(
        ge=0,
        le=2,
        description="0: Month-to-month, 1: One year, 2: Two years",
    )
    support_calls: int = Field(ge=0)


class ChurnResponse(BaseModel):
    churn_prediction: int
    churn_status: str
    churn_probability: float


try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

except Exception as error:
    model = None
    scaler = None
    print(f"Model loading failed: {error}")


@app.get("/")
def home() -> dict:
    return {
        "message": "Customer Churn Prediction API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health_check() -> dict:
    if model is None or scaler is None:
        return {
            "status": "unhealthy",
            "message": "Model or scaler is not loaded",
        }

    return {
        "status": "healthy",
        "message": "Model and scaler loaded successfully",
    }


@app.post("/predict", response_model=ChurnResponse)
def predict_churn(customer: ChurnRequest) -> ChurnResponse:
    if model is None or scaler is None:
        raise HTTPException(
            status_code=500,
            detail="Model is not available",
        )

    try:
        input_data = pd.DataFrame(
            [
                {
                    "tenure": customer.tenure,
                    "monthly_charges": customer.monthly_charges,
                    "total_charges": customer.total_charges,
                    "contract_type": customer.contract_type,
                    "support_calls": customer.support_calls,
                }
            ]
        )

        scaled_data = scaler.transform(input_data)

        prediction = int(model.predict(scaled_data)[0])
        probability = float(model.predict_proba(scaled_data)[0][1])

        churn_status = (
            "Customer is likely to churn"
            if prediction == 1
            else "Customer is likely to stay"
        )

        return ChurnResponse(
            churn_prediction=prediction,
            churn_status=churn_status,
            churn_probability=round(probability, 4),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        ) from error