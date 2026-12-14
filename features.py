"""
Ingeniería de características del ACA 1 — Telco Customer Churn.

IMPORTANTE: esta lógica debe ser idéntica a la del notebook
`ACA1_Telco_Churn.ipynb`. El pipeline de sklearn fue entrenado con este
mismo orden de columnas y con estas mismas transformaciones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services",
    "is_new_customer",
    "avg_charge",
    "charge_ratio",
    "has_family",
    "contract_risk",
    "payment_risk",
    "service_intensity",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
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

FEATURE_ORDER = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _service_flag(series: pd.Series) -> pd.Series:
    return (
        series.replace({"No internet service": "No", "No phone service": "No"})
        .map({"Yes": 1, "No": 0})
        .astype(int)
    )


def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Convierte datos crudos del cliente en las 28 variables del modelo."""
    df = raw_df.copy()

    # Tipos y valores faltantes
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    estimated = df["MonthlyCharges"] * df["tenure"].clip(lower=1)
    df["TotalCharges"] = df["TotalCharges"].fillna(estimated)

    df["SeniorCitizen"] = (
        df["SeniorCitizen"].replace({"Yes": 1, "No": 0}).astype(int)
    )

    # Banderas de servicios
    for col in SERVICE_COLS:
        df[f"{col}_flag"] = _service_flag(df[col])

    df["num_services"] = df[[f"{col}_flag" for col in SERVICE_COLS]].sum(axis=1)
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
    ).astype(str)

    df["avg_charge"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["charge_ratio"] = df["MonthlyCharges"] / df["avg_charge"].replace(0, np.nan)
    df["charge_ratio"] = df["charge_ratio"].fillna(1.0)
    df["has_family"] = (
        (df["Partner"] == "Yes") | (df["Dependents"] == "Yes")
    ).astype(int)
    df["contract_risk"] = (df["Contract"] == "Month-to-month").astype(int)
    df["payment_risk"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["service_intensity"] = df["num_services"] / 8

    return df[FEATURE_ORDER].copy()
