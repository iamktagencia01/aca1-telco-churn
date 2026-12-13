"""
ACA 1 — Telco Customer Churn
Aplicación interactiva en Streamlit.

Ejecutar:
    streamlit run app.py
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import build_matrix

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "best_model.pkl"
METRICS_PATH = BASE / "artifacts" / "metrics.json"
IMPORTANCE_PATH = BASE / "artifacts" / "feature_importance.csv"
CLEAN_DATA_PATH = BASE / "data" / "telco_clean.csv"

st.set_page_config(
    page_title="Telco Churn — ACA 1",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Carga de artefactos
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(CLEAN_DATA_PATH)


model = load_model()
metrics = load_metrics()
importance = load_importance()
data = load_data()

MODEL_NAME = metrics["mejor_modelo"]
MODEL_ROW = next(m for m in metrics["modelos"] if m["modelo"] == MODEL_NAME)
THRESHOLD = MODEL_ROW["umbral"]

NUMERIC = metrics["variables_numericas"]
CATEGORICAL = metrics["variables_categoricas"]

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def risk_band(probability: float):
    if probability < 0.35:
        return "Bajo", "🟢", "#2E7D32"
    if probability < THRESHOLD:
        return "Medio", "🟡", "#F9A825"
    return "Alto", "🔴", "#C62828"


def build_features(values: dict) -> pd.DataFrame:
    """Construye la fila de entrada usando la ingeniería compartida."""
    return build_matrix(pd.DataFrame([values]))


def predict(probability: float):
    return int(probability >= THRESHOLD)


def drivers(values: dict):
    """Señales de riesgo legibles para el asesor comercial."""
    signals = []
    if values["Contract"] == "Month-to-month":
        signals.append("Contrato mes a mes: no hay compromiso de permanencia.")
    if values["PaymentMethod"] == "Electronic check":
        signals.append("Pago con cheque electrónico: método asociado a mayor churn.")
    if values["tenure"] <= 12:
        signals.append(f"Antigüedad baja ({values['tenure']} meses): etapa crítica de onboarding.")
    if values["InternetService"] == "Fiber optic":
        signals.append("Fibra óptica: mayor exposición a competencia y sensibilidad al precio.")
    if values["TechSupport"] == "No":
        signals.append("Sin soporte técnico contratado.")
    if values["OnlineSecurity"] == "No":
        signals.append("Sin seguridad en línea contratada.")
    if values["MonthlyCharges"] >= 80:
        signals.append(f"Cargo mensual alto ({values['MonthlyCharges']:.0f}): revisar relación precio-valor.")
    return signals or ["Sin señales de riesgo dominantes; el perfil se parece al de clientes que permanecen."]


def suggested_action(band: str, signals: list[str]) -> str:
    if band == "Alto":
        return (
            "Priorizar contacto humano en las próximas 48 horas. Ofrecer retención "
            "personalizada: revisión de plan, descuento temporal o migración a contrato "
            "con compromiso. Documentar el motivo de la llamada."
        )
    if band == "Medio":
        return (
            "Incluir en campaña preventiva: correo o llamada con propuesta de valor, "
            "revisión de servicios y oferta de soporte. Revisar en 30 días."
        )
    return (
        "Mantener en el flujo normal de comunicación. No gastar incentivo de retención "
        "salvo que aparezca una señal nueva."
    )


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("📉 Telco Customer Churn")
st.caption(
    "ACA 1 — Aprendizaje Automático · Especialización en IA — CUN · "
    "Modelo comparativo: regresión logística, Random Forest y MLP"
)

st.markdown(
    """
    Esta aplicación estima la **probabilidad de abandono** de un cliente de
    telecomunicaciones a partir de su perfil, servicios, contrato y facturación.
    El resultado se presenta como probabilidad, banda de riesgo y acción sugerida.
    """
)

# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------
tab_predict, tab_compare, tab_data = st.tabs(
    ["🔮 Predicción individual", "📊 Comparación de modelos", "🗂️ Datos y variables"]
)

# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Perfil del cliente")

    preset = st.radio(
        "Cargar un perfil de ejemplo",
        ["Manual", "Alto riesgo", "Riesgo medio", "Bajo riesgo"],
        horizontal=True,
    )

    presets = {
        "Alto riesgo": dict(
            gender="Female", SeniorCitizen=0, Partner="No", Dependents="No",
            tenure=3, PhoneService="Yes", MultipleLines="No",
            InternetService="Fiber optic", OnlineSecurity="No", OnlineBackup="No",
            DeviceProtection="No", TechSupport="No", StreamingTV="Yes",
            StreamingMovies="Yes", Contract="Month-to-month", PaperlessBilling="Yes",
            PaymentMethod="Electronic check", MonthlyCharges=95.0, TotalCharges=285.0,
        ),
        "Riesgo medio": dict(
            gender="Male", SeniorCitizen=0, Partner="Yes", Dependents="No",
            tenure=30, PhoneService="Yes", MultipleLines="Yes",
            InternetService="DSL", OnlineSecurity="Yes", OnlineBackup="No",
            DeviceProtection="Yes", TechSupport="No", StreamingTV="Yes",
            StreamingMovies="No", Contract="Month-to-month", PaperlessBilling="Yes",
            PaymentMethod="Electronic check", MonthlyCharges=75.0, TotalCharges=2250.0,
        ),
        "Bajo riesgo": dict(
            gender="Female", SeniorCitizen=0, Partner="Yes", Dependents="Yes",
            tenure=60, PhoneService="Yes", MultipleLines="Yes",
            InternetService="DSL", OnlineSecurity="Yes", OnlineBackup="Yes",
            DeviceProtection="Yes", TechSupport="Yes", StreamingTV="No",
            StreamingMovies="No", Contract="Two year", PaperlessBilling="No",
            PaymentMethod="Bank transfer (automatic)", MonthlyCharges=55.0, TotalCharges=3300.0,
        ),
    }
    defaults = presets.get(preset, presets["Riesgo medio"])

    def k(name):
        return f"{name}_{preset}"

    with st.form("form_cliente"):
        st.markdown("**Perfil y facturación**")
        c1, c2, c3, c4 = st.columns(4)
        gender = c1.selectbox("Género", ["Female", "Male"], index=0 if defaults["gender"] == "Female" else 1, key=k("gender"))
        senior = c2.selectbox("Adulto mayor", [0, 1], index=defaults["SeniorCitizen"], key=k("senior"))
        partner = c3.selectbox("Pareja", ["No", "Yes"], index=0 if defaults["Partner"] == "No" else 1, key=k("partner"))
        dependents = c4.selectbox("Dependientes", ["No", "Yes"], index=0 if defaults["Dependents"] == "No" else 1, key=k("dependents"))

        c1, c2, c3 = st.columns(3)
        tenure = c1.slider("Antigüedad (meses)", 0, 72, int(defaults["tenure"]), key=k("tenure"))
        monthly = c2.number_input("Cargo mensual", min_value=0.0, max_value=200.0, value=float(defaults["MonthlyCharges"]), step=0.5, key=k("monthly"))
        total = c3.number_input("Cargo total acumulado", min_value=0.0, max_value=10000.0, value=float(defaults["TotalCharges"]), step=10.0, key=k("total"))

        st.markdown("**Servicios contratados**")
        c1, c2, c3 = st.columns(3)
        phone = c1.selectbox("Teléfono", ["No", "Yes"], index=0 if defaults["PhoneService"] == "No" else 1, key=k("phone"))
        multiple = c2.selectbox("Múltiples líneas", ["No", "No phone service", "Yes"], index=["No", "No phone service", "Yes"].index(defaults["MultipleLines"]), key=k("multiple"))
        internet = c3.selectbox("Internet", ["DSL", "Fiber optic", "No"], index=["DSL", "Fiber optic", "No"].index(defaults["InternetService"]), key=k("internet"))

        c1, c2, c3 = st.columns(3)
        security = c1.selectbox("Seguridad en línea", ["No", "No internet service", "Yes"], index=["No", "No internet service", "Yes"].index(defaults["OnlineSecurity"]), key=k("security"))
        backup = c2.selectbox("Respaldo en línea", ["No", "No internet service", "Yes"], index=["No", "No internet service", "Yes"].index(defaults["OnlineBackup"]), key=k("backup"))
        protection = c3.selectbox("Protección de dispositivos", ["No", "No internet service", "Yes"], index=["No", "No internet service", "Yes"].index(defaults["DeviceProtection"]), key=k("protection"))

        c1, c2, c3 = st.columns(3)
        support = c1.selectbox("Soporte técnico", ["No", "No internet service", "Yes"], index=["No", "No internet service", "Yes"].index(defaults["TechSupport"]), key=k("support"))
        tv = c2.selectbox("Streaming TV", ["No", "No internet service", "Yes"], index=["No", "No internet service", "Yes"].index(defaults["StreamingTV"]), key=k("tv"))
        movies = c3.selectbox("Streaming películas", ["No", "No internet service", "Yes"], index=["No", "No internet service", "Yes"].index(defaults["StreamingMovies"]), key=k("movies"))

        st.markdown("**Contrato y pago**")
        c1, c2, c3 = st.columns(3)
        contract = c1.selectbox("Contrato", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(defaults["Contract"]), key=k("contract"))
        paperless = c2.selectbox("Facturación electrónica", ["No", "Yes"], index=0 if defaults["PaperlessBilling"] == "No" else 1, key=k("paperless"))
        payment = c3.selectbox(
            "Método de pago",
            ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
            index=["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"].index(defaults["PaymentMethod"]),
            key=k("payment"),
        )

        submitted = st.form_submit_button("Calcular riesgo", type="primary", width="stretch")

    if submitted:
        values = dict(
            gender=gender, SeniorCitizen=senior, Partner=partner, Dependents=dependents,
            tenure=tenure, PhoneService=phone, MultipleLines=multiple,
            InternetService=internet, OnlineSecurity=security, OnlineBackup=backup,
            DeviceProtection=protection, TechSupport=support, StreamingTV=tv,
            StreamingMovies=movies, Contract=contract, PaperlessBilling=paperless,
            PaymentMethod=payment, MonthlyCharges=monthly, TotalCharges=total,
        )
        X_new = build_features(values)
        probability = float(model.predict_proba(X_new)[0, 1])
        band, icon, color = risk_band(probability)
        prediction = predict(probability)
        signals = drivers(values)

        st.divider()
        r1, r2, r3 = st.columns([1, 1, 2])
        r1.metric("Probabilidad de churn", f"{probability:.1%}")
        r2.metric("Banda de riesgo", f"{icon} {band}")
        r3.metric(
            "Decisión con umbral del modelo",
            "Abandona" if prediction else "Permanece",
            help=f"Umbral ajustado: {THRESHOLD:.0%}. Por encima de este valor el modelo clasifica como churn.",
        )

        st.progress(min(probability, 1.0))
        st.markdown(
            f"<div style='padding:14px 18px;border-left:6px solid {color};background:{color}12;border-radius:8px'>"
            f"<b>{icon} Riesgo {band.lower()}.</b> {suggested_action(band, signals)}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Señales que explican el resultado")
        for signal in signals:
            st.markdown(f"- {signal}")

        with st.expander("Ver el registro enviado al modelo"):
            st.dataframe(X_new.T.rename(columns={0: "valor"}).astype(str), width="stretch")

# ---------------------------------------------------------------------------
# Comparación
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Comparación de los tres modelos")
    st.markdown(
        "Misma división de datos, mismo preprocesamiento y umbral elegido en validación. "
        "La métrica principal es **F1 macro**; para negocio importa además el **recall de churn**."
    )

    table = pd.DataFrame(metrics["modelos"]).set_index("modelo")
    cols = ["umbral", "accuracy", "precision_churn", "recall_churn", "f1_churn", "f1_macro", "roc_auc", "pr_auc", "tiempo_entrenamiento_s"]
    display_table = table[cols].rename(columns={
        "umbral": "Umbral",
        "accuracy": "Accuracy",
        "precision_churn": "Precisión churn",
        "recall_churn": "Recall churn",
        "f1_churn": "F1 churn",
        "f1_macro": "F1 macro",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "tiempo_entrenamiento_s": "Tiempo (s)",
    })
    st.dataframe(
        display_table.style.format({
            "Umbral": "{:.0%}", "Accuracy": "{:.1%}", "Precisión churn": "{:.1%}",
            "Recall churn": "{:.1%}", "F1 churn": "{:.3f}", "F1 macro": "{:.3f}",
            "ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Tiempo (s)": "{:.2f}",
        }),
        width="stretch",
    )

    st.markdown(f"**Modelo cargado en la app:** {MODEL_NAME} (mejor F1 macro).")
    st.bar_chart(display_table[["F1 macro", "Recall churn", "ROC-AUC"]])

    st.info(
        "Lectura: el mejor F1 macro no siempre es el mejor recall. Si el costo de perder "
        "un cliente es alto, conviene revisar Random Forest y ajustar el umbral hacia abajo."
    )

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Dataset y variables")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Clientes", f"{metrics['dataset']['filas']:,}")
    d2.metric("Tasa de churn", f"{metrics['dataset']['tasa_churn']:.1%}")
    d3.metric("Entrenamiento", f"{metrics['dataset']['train']:,}")
    d4.metric("Prueba", f"{metrics['dataset']['test']:,}")

    st.markdown(
        "**Fuente:** IBM Sample Data Sets. (2018). *Telco Customer Churn* [Conjunto de datos]. "
        "Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
    )

    st.markdown("#### Distribución de la variable objetivo")
    churn_counts = data["Churn"].value_counts().rename({0: "Permanece", 1: "Abandona"})
    st.bar_chart(churn_counts)

    st.markdown("#### Variables más importantes (Random Forest)")
    top = importance.head(15).sort_values("importancia")
    st.bar_chart(top.set_index("variable")["importancia"])

    with st.expander("Ver resumen descriptivo del dataset"):
        st.dataframe(data.describe().T, width="stretch")

# ---------------------------------------------------------------------------
# Pie
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "ACA 1 · Aprendizaje Automático · CUN · Docente: Hamilton Rivera Flor · "
    "Modelo entrenado con datos históricos; no reemplaza la decisión del asesor comercial."
)
