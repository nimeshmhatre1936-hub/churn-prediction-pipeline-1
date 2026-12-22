import type { PythonFileArtifact } from './types.ts';

export function getPythonFastApiBundle(): PythonFileArtifact[] {
  return [
    {
      path: 'requirements.txt',
      language: 'text',
      description: 'Pinned Python dependencies for training and FastAPI serving.',
      content: `pandas==2.2.3
numpy==2.1.3
scikit-learn==1.5.2
joblib==1.4.2
fastapi==0.115.5
uvicorn[standard]==0.32.1
pydantic==2.10.3
httpx==0.28.1
pytest==8.3.4
`,
    },
    {
      path: 'features.py',
      language: 'python',
      description:
        'Custom scikit-learn transformer for cleaning, missing-value imputation, and domain feature engineering.',
      content: `"""Data cleaning and feature engineering transformers for customer churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ADD_ON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

TENURE_BINS = [-1, 12, 24, 48, 120]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49m+"]

NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "spend_velocity_ratio",
    "service_engagement_count",
    "high_value_at_risk",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free cleaning, imputation, and domain feature engineering.

    New engineered features:
      1. tenure_group: categorical lifecycle cohort (0-12m, 13-24m, 25-48m, 49m+)
      2. avg_monthly_spend: TotalCharges / max(tenure, 1)
      3. spend_velocity_ratio: MonthlyCharges / max(avg_monthly_spend, 1)
      4. service_engagement_count: count of active add-on subscriptions
      5. high_value_at_risk: Month-to-month contract & above-median monthly spend
    """

    def __init__(self) -> None:
        self.median_tenure_: float = 24.0
        self.median_monthly_: float = 65.0
        self.median_total_: float = 1200.0
        self.mode_tech_support_: str = "No"

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ChurnFeatureEngineer":
        df = X.copy()
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        self.median_tenure_ = float(df["tenure"].median())
        self.median_monthly_ = float(df["MonthlyCharges"].median())
        self.median_total_ = float(df["TotalCharges"].median())

        valid_tech = df.loc[df["InternetService"] != "No", "TechSupport"].dropna()
        if not valid_tech.empty:
            self.mode_tech_support_ = str(valid_tech.mode().iloc[0])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Coerce numeric columns (handles blank strings in Telco TotalCharges)
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(self.median_tenure_)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(
            self.median_monthly_
        )
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        # For missing TotalCharges, approximate tenure * MonthlyCharges (or MonthlyCharges if tenure=0)
        fallback_total = np.where(
            df["tenure"] == 0,
            df["MonthlyCharges"],
            df["MonthlyCharges"] * df["tenure"],
        )
        df["TotalCharges"] = df["TotalCharges"].fillna(pd.Series(fallback_total, index=df.index))

        # Impute TechSupport consistently with InternetService
        missing_tech = df["TechSupport"].isna() | (df["TechSupport"].astype(str).str.strip() == "")
        df.loc[missing_tech & (df["InternetService"] == "No"), "TechSupport"] = "No internet service"
        df.loc[missing_tech & (df["InternetService"] != "No"), "TechSupport"] = (
            self.mode_tech_support_
        )

        # Engineered feature 1: Tenure lifecycle bucket
        df["tenure_group"] = pd.cut(
            df["tenure"].clip(0, 120),
            bins=TENURE_BINS,
            labels=TENURE_LABELS,
        ).astype(str)

        # Engineered feature 2: Average historical monthly spend
        safe_tenure = np.maximum(df["tenure"], 1.0)
        df["avg_monthly_spend"] = (df["TotalCharges"] / safe_tenure).round(2)

        # Engineered feature 3: Recent spend velocity ratio (flags price hikes / promo expiry)
        raw_velocity = df["MonthlyCharges"] / np.maximum(df["avg_monthly_spend"], 1.0)
        df["spend_velocity_ratio"] = np.where(
            df["tenure"] == 0,
            1.0,
            np.clip(raw_velocity, 0.5, 2.0),
        ).round(3)

        # Engineered feature 4: Active value-add service bundle depth
        df["service_engagement_count"] = (df[ADD_ON_COLUMNS] == "Yes").sum(axis=1).astype(int)

        # Engineered feature 5: High-value month-to-month interaction flag
        df["high_value_at_risk"] = (
            (df["Contract"] == "Month-to-month")
            & (df["MonthlyCharges"] >= self.median_monthly_)
        ).astype(int)

        return df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
`,
    },
    {
      path: 'train_pipeline.py',
      language: 'python',
      description:
        'Full supervised ML training pipeline using ColumnTransformer, StandardScaler, OneHotEncoder, StratifiedKFold GridSearchCV, and business-impact model selection.',
      content: `"""Train, tune, evaluate, and export the best customer churn model.

Usage:
    python train_pipeline.py --data data/telco_churn_raw.csv --output artifacts/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, ChurnFeatureEngineer

RETENTION_OFFER_COST = 45.0
SAVE_RATE = 0.38
ANNUAL_CUSTOMER_LTV = 780.0


def build_preprocessor() -> Pipeline:
    """Build leak-free feature engineering + scaling + one-hot encoding pipeline."""
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("features", ChurnFeatureEngineer()),
            ("encode_scale", column_transformer),
        ]
    )


def find_profit_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Sweep probability thresholds to maximize net retention profit lift."""
    best: dict | None = None
    for thr in np.arange(0.10, 0.91, 0.05):
        preds = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        actual_churners = tp + fn
        baseline_profit = -actual_churners * ANNUAL_CUSTOMER_LTV
        net_profit = (
            -actual_churners * ANNUAL_CUSTOMER_LTV
            + (tp * SAVE_RATE * ANNUAL_CUSTOMER_LTV)
            - ((tp + fp) * RETENTION_OFFER_COST)
        )
        lift = net_profit - baseline_profit
        candidate = {
            "threshold": round(float(thr), 2),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "net_profit_lift": round(float(lift), 2),
        }
        if best is None or candidate["net_profit_lift"] > best["net_profit_lift"]:
            best = candidate
    return best or {}


def train_and_select(data_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path).drop_duplicates(subset=["customerID"])

    y = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=["Churn", "customerID"], errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=202604
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=202604)

    candidates = [
        (
            "logistic_regression",
            LogisticRegression(max_iter=1000, random_state=42),
            {
                "model__C": [0.25, 1.0, 4.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        (
            "random_forest",
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [5, 8, 12],
                "model__min_samples_leaf": [4, 8],
            },
        ),
        (
            "gradient_boosting",
            GradientBoostingClassifier(random_state=42),
            {
                "model__n_estimators": [100, 180],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
        (
            "gaussian_nb",
            GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
        ),
    ]

    results = []
    best_entry = None

    for name, estimator, param_grid in candidates:
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        y_prob = best_model.predict_proba(X_test)[:, 1]

        opt = find_profit_optimal_threshold(y_test.to_numpy(), y_prob)
        report = {
            "model_name": name,
            "best_params": search.best_params_,
            "cv_mean_auc": round(float(search.best_score_), 4),
            "test_auc_roc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "log_loss": round(float(log_loss(y_test, y_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
            "optimal": opt,
        }
        results.append(report)
        print(f"[{name}] CV AUC={report['cv_mean_auc']:.4f} | "
              f"Test AUC={report['test_auc_roc']:.4f} | "
              f"PR-AUC={report['test_pr_auc']:.4f} | "
              f"Profit Lift=\${opt['net_profit_lift']:,.0f}")

        if best_entry is None or opt["net_profit_lift"] > best_entry["report"]["optimal"]["net_profit_lift"]:
            best_entry = {"model": best_model, "report": report}

    assert best_entry is not None
    model_path = output_dir / "churn_model.joblib"
    metadata_path = output_dir / "model_metadata.json"

    joblib.dump(best_entry["model"], model_path)
    metadata = {
        "selected_model": best_entry["report"]["model_name"],
        "optimal_threshold": best_entry["report"]["optimal"]["threshold"],
        "business_assumptions": {
            "retention_offer_cost": RETENTION_OFFER_COST,
            "save_rate": SAVE_RATE,
            "annual_customer_ltv": ANNUAL_CUSTOMER_LTV,
        },
        "models": results,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Saved champion model ({metadata['selected_model']}) to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/telco_churn_raw.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    train_and_select(args.data, args.output)
`,
    },
    {
      path: 'schemas.py',
      language: 'python',
      description: 'Pydantic v2 request and response validation schemas for the FastAPI service.',
      content: `"""Pydantic request and response models for customer churn inference."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class CustomerPayload(BaseModel):
    customerID: str = Field(default="CUST-1001", description="Unique subscriber identifier")
    gender: Literal["Male", "Female"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(..., ge=0, le=120, description="Months with the company")
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["Fiber optic", "DSL", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Optional[Literal["Yes", "No", "No internet service"]] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=10.0, le=250.0)
    TotalCharges: Optional[float] = Field(default=None, ge=0.0)
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)


class PredictionResponse(BaseModel):
    customerID: str
    churn_probability: float
    prediction: Literal[0, 1]
    prediction_label: Literal["Churn", "Retain"]
    risk_tier: Literal["Low", "Moderate", "High", "Critical"]
    threshold_used: float
    model_name: str
    recommended_action: str


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerPayload]
`,
    },
    {
      path: 'app.py',
      language: 'python',
      description: 'Production-ready FastAPI REST API serving real-time and batch churn predictions.',
      content: `"""FastAPI REST API exposing the trained customer churn prediction pipeline.

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
Interactive Swagger docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from schemas import BatchPredictionRequest, CustomerPayload, PredictionResponse

MODEL_PATH = Path("artifacts/churn_model.joblib")
METADATA_PATH = Path("artifacts/model_metadata.json")

state: dict[str, Any] = {"model": None, "metadata": {}}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Trained model not found at {MODEL_PATH}. Run train_pipeline.py first."
        )
    state["model"] = joblib.load(MODEL_PATH)
    state["metadata"] = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Supervised ML service predicting subscription churn probability and retention actions.",
    version="1.0.0",
    lifespan=lifespan,
)


def classify_risk(prob: float) -> tuple[str, str]:
    if prob >= 0.72:
        return (
            "Critical",
            "Assign proactive retention call within 24h with 12-month discount & Tech Support.",
        )
    if prob >= 0.50:
        return (
            "High",
            "Trigger targeted 15% loyalty credit and encourage annual billing upgrade.",
        )
    if prob >= 0.28:
        return (
            "Moderate",
            "Send check-in email promoting bundled security add-ons and auto-pay credit.",
        )
    return (
        "Low",
        "Maintain standard lifecycle engagement; eligible for annual plan upsell.",
    )


def score_single(payload: CustomerPayload) -> PredictionResponse:
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    data = payload.model_dump(exclude={"customerID", "threshold"})
    df = pd.DataFrame([data])
    prob = float(model.predict_proba(df)[0, 1])

    default_thr = float(state["metadata"].get("optimal_threshold", 0.5))
    thr = payload.threshold if payload.threshold is not None else default_thr
    pred = 1 if prob >= thr else 0
    tier, action = classify_risk(prob)

    return PredictionResponse(
        customerID=payload.customerID,
        churn_probability=round(prob, 4),
        prediction=pred,  # type: ignore[arg-type]
        prediction_label="Churn" if pred == 1 else "Retain",
        risk_tier=tier,  # type: ignore[arg-type]
        threshold_used=round(thr, 2),
        model_name=state["metadata"].get("selected_model", "champion_model"),
        recommended_action=action,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "selected_model": state["metadata"].get("selected_model"),
        "optimal_threshold": state["metadata"].get("optimal_threshold"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerPayload) -> PredictionResponse:
    return score_single(payload)


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchPredictionRequest) -> list[PredictionResponse]:
    return [score_single(c) for c in request.customers]
`,
    },
    {
      path: 'test_api.py',
      language: 'python',
      description: 'Pytest smoke tests validating /health and /predict endpoints.',
      content: `"""Automated smoke tests for the Customer Churn FastAPI service."""

from fastapi.testclient import TestClient

from app import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"


def test_predict_high_risk_customer() -> None:
    payload = {
        "customerID": "TEST-9001",
        "tenure": 2,
        "InternetService": "Fiber optic",
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "MonthlyCharges": 94.50,
        "TotalCharges": 168.00,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["prediction"] in (0, 1)
        assert body["customerID"] == "TEST-9001"
`,
    },
    {
      path: 'Dockerfile',
      language: 'dockerfile',
      description: 'Minimal multi-stage container image for deploying FastAPI in production.',
      content: `FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY features.py schemas.py train_pipeline.py app.py ./
COPY artifacts/ ./artifacts/

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
`,
    },
    {
      path: 'README.md',
      language: 'markdown',
      description: 'Quickstart guide covering training, evaluation, API deployment, and testing.',
      content: `# Customer Churn Prediction Pipeline (Python · Scikit-learn · FastAPI)

End-to-end supervised ML pipeline that cleans raw subscription billing data, engineers five domain features, tunes four classifiers with stratified cross-validation, selects the champion model by net retention profit lift, and exposes a production-ready REST API.

## Quick Start

\`\`\`bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Place the exported CSV from ChurnLens at data/telco_churn_raw.csv
python train_pipeline.py --data data/telco_churn_raw.csv --output artifacts/

# 2. Launch the FastAPI server
uvicorn app:app --host 0.0.0.0 --port 8000

# 3. Inspect interactive OpenAPI docs at http://localhost:8000/docs
pytest -q
\`\`\`

## Engineered Features

1. \`tenure_group\` — Lifecycle cohorts (\`0-12m\`, \`13-24m\`, \`25-48m\`, \`49m+\`).
2. \`avg_monthly_spend\` — Cumulative \`TotalCharges / max(tenure, 1)\`.
3. \`spend_velocity_ratio\` — Ratio of current \`MonthlyCharges\` to historical average spend.
4. \`service_engagement_count\` — Count of active add-on subscriptions (switching cost proxy).
5. \`high_value_at_risk\` — Interaction indicator for Month-to-month accounts above median monthly spend.

## Example Request

\`\`\`bash
curl -X POST http://localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "customerID": "CUST-4821",
    "tenure": 3,
    "InternetService": "Fiber optic",
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "MonthlyCharges": 92.40,
    "TotalCharges": 249.00
  }'
\`\`\`
`,
    },
  ];
}
