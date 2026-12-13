"""Ingeniería de características compartida entre notebook, app y pruebas."""
from __future__ import annotations

import numpy as np
import pandas as pd

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "num_services",
    "is_new_customer", "avg_charge", "charge_ratio", "has_family",
    "contract_risk", "payment_risk", "service_intensity",
]

CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "tenure_group",
]


def service_flag(series: pd.Series) -> pd.Series:
    return (
        series.replace({"No internet service": "No", "No phone service": "No"})
        .map({"Yes": 1, "No": 0})
        .astype(int)
    )


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega variables de negocio a un DataFrame con las columnas originales."""
    out = df.copy()

    for col in SERVICE_COLS:
        out[f"{col}_flag"] = service_flag(out[col])

    out["num_services"] = out[[f"{col}_flag" for col in SERVICE_COLS]].sum(axis=1)
    out["is_new_customer"] = (out["tenure"] <= 6).astype(int)
    out["tenure_group"] = pd.cut(
        out["tenure"], bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
    )
    out["avg_charge"] = out["TotalCharges"] / out["tenure"].clip(lower=1)
    out["charge_ratio"] = out["MonthlyCharges"] / out["avg_charge"].replace(0, np.nan)
    out["charge_ratio"] = out["charge_ratio"].fillna(1.0)
    out["has_family"] = ((out["Partner"] == "Yes") | (out["Dependents"] == "Yes")).astype(int)
    out["contract_risk"] = (out["Contract"] == "Month-to-month").astype(int)
    out["payment_risk"] = (out["PaymentMethod"] == "Electronic check").astype(int)
    out["service_intensity"] = out["num_services"] / 8

    return out.drop(columns=[f"{col}_flag" for col in SERVICE_COLS])


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve la matriz con el orden exacto de variables del modelo."""
    return add_features(df)[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
