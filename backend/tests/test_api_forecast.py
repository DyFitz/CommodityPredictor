"""
End-to-end smoke tests for the API: train -> predict.

Covers both models via parametrisation and asserts:
    - training returns an artifact path;
    - future-date predictions include lower/median/upper;
    - quantiles are monotone (lower <= median <= upper);
    - outputs are deterministic with TEST_MODE / fixed seeds.
"""
from __future__ import annotations
from datetime import timedelta
import pytest
from pydantic import BaseModel, Field


class TrainResponse(BaseModel):
    status: str = Field(...)
    model: str = Field(...)
    saved_to: str = Field(...)

class PredictionResponse(BaseModel):
    model: str = Field(...)
    date: str = Field(...)
    lower: float = Field(...)
    median: float = Field(...)
    upper: float = Field(...)

@pytest.mark.parametrize("model", ["qrf", "xgb"])
def test_train_and_predict_future_is_monotone(api_train, api_predict, prepared_dataset, data_end, model: str):
    """Happy path: train then predict a date approx 1 week into the future."""

    _ = prepared_dataset  # trigger fixture
    
    # Train
    train_response = api_train(model)
    assert train_response.status_code == 200, train_response.text
    train = TrainResponse(**train_response.json())
    assert train.model == model
    assert train.saved_to.endswith(".joblib")  # artifact path returned

    # Predict a future date
    target = (data_end + timedelta(days = 7)).isoformat()
    predict_response = api_predict(model, target)
    assert predict_response.status_code == 200, predict_response.text
    predict = PredictionResponse(**predict_response.json())

    # Minimal contract plus monotonicity
    assert predict.date == target
    assert predict.lower <= predict.median <= predict.upper, "Quantiles must be monotone"

@pytest.mark.parametrize("model", ["qrf", "xgb"])
def test_predictions_are_deterministic(api_train, api_predict, prepared_dataset, data_end, model: str):
    """With TEST_MODE and fixed seeds, identical inputs should yield identical outputs."""

    _ = prepared_dataset  # trigger fixture

    # Ensure a fresh training run (keeps the test independent)
    assert api_train(model).status_code == 200

    target = (data_end + timedelta(days = 5)).isoformat()
    response1 = api_predict(model, target)
    response2 = api_predict(model, target)
    assert response1.status_code == 200 and response2.status_code == 200, (response1.text, response2.text)

    prediction1 = PredictionResponse(**response1.json())
    prediction2 = PredictionResponse(**response2.json())
    assert prediction1 == prediction2, f"Non-deterministic outputs:\n{prediction1}\n{prediction2}"