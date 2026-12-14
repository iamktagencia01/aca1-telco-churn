"""
ACA 1 — Telco Customer Churn
Aplicación de simulación para toma de decisiones.

Secciones:
1. Simulador de cliente (abre por defecto)
2. Comparativa de modelos
3. Lectura de negocio
4. Factores de riesgo y sobre el proyecto
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from features import FEATURE_ORDER, build_features

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
ARTIFACTS = BASE / "artifacts"
DATA_PATH = BASE / "data" / "telco_clean.csv"

st.set_page_config(
    page_title="Churn Telco — Simulador de retención",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Estilos
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
  .block-container { padding-top: 1.2rem; max-width: 1250px; }
  .hero {
    background: linear-gradient(120deg, #0B2545 0%, #13315C 55%, #2E86AB 100%);
    color: white; padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;
  }
  .hero h1 { margin: 0 0 6px; font-size: 2rem; line-height: 1.1; }
  .hero p { margin: 0; color: #D7E8F2; font-size: 1.02rem; }
  .kpi {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 14px 16px;
  }
  .kpi b { display: block; font-size: 1.55rem; color: #0B2545; line-height: 1.1; }
  .kpi span { color: #64748B; font-size: .82rem; text-transform: uppercase; letter-spacing: .4px; }
  .callout {
    background: #EAF4F9; border-left: 5px solid #2E86AB; border-radius: 10px;
    padding: 13px 16px; color: #13315C;
  }
  .risk-high { border-left: 6px solid #E4572E; background: #FEF2F2; }
  .risk-mid { border-left: 6px solid #F59E0B; background: #FFFBEB; }
  .risk-low { border-left: 6px solid #2E86AB; background: #EFF8FC; }
  .small { color: #64748B; font-size: .86rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Carga de artefactos
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    files = {
        "Regresión logística": "logistica.pkl",
        "Random Forest": "random_forest.pkl",
        "MLP": "mlp.pkl",
    }
    loaded = {}
    for name, filename in files.items():
        path = MODELS_DIR / filename
        if not path.exists():
            st.error(f"Falta el modelo `{filename}` en `models/`.")
            st.stop()
        loaded[name] = joblib.load(path)
    return loaded


@st.cache_data
def load_metrics():
    path = ARTIFACTS / "metrics.json"
    if not path.exists():
        st.error("Falta `artifacts/metrics.json`.")
        st.stop()
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_test_predictions():
    path = ARTIFACTS / "test_predictions.csv"
    if not path.exists():
        st.error("Falta `artifacts/test_predictions.csv`.")
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def load_importance():
    path = ARTIFACTS / "feature_importance.csv"
    if not path.exists():
        st.error("Falta `artifacts/feature_importance.csv`.")
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def load_clean_data():
    if not DATA_PATH.exists():
        st.error("Falta `data/telco_clean.csv`.")
        st.stop()
    return pd.read_csv(DATA_PATH)


MODELS = load_models()
METRICS = load_metrics()
TEST = load_test_predictions()
IMPORTANCE = load_importance()
CLEAN = load_clean_data()

METRICS_BY_MODEL = {m["modelo"]: m for m in METRICS["modelos"]}
BEST_MODEL = METRICS["mejor_modelo"]
MODEL_COLORS = {
    "Regresión logística": "#2E86AB",
    "Random Forest": "#E4572E",
    "MLP": "#6A4C93",
}
FEATURES = METRICS["variables_numericas"] + METRICS["variables_categoricas"]
BASE_RATE = METRICS["dataset"]["tasa_churn"]
MEDIAN_TOTAL = float(CLEAN["TotalCharges"].median())

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def band_for(probability: float, threshold: float) -> tuple[str, str]:
    if probability >= threshold:
        return "Alto", "risk-high"
    if probability >= 0.6 * threshold:
        return "Medio", "risk-mid"
    return "Bajo", "risk-low"


def action_for(band: str) -> tuple[str, str]:
    if band == "Alto":
        return (
            "Contacto humano en 48 horas",
            "Priorizar una llamada de retención: revisar plan, ofrecer descuento temporal "
            "o migración a contrato con compromiso. Registrar el motivo de la llamada.",
        )
    if band == "Medio":
        return (
            "Campaña preventiva",
            "Incluir en correo o llamada con propuesta de valor, revisión de servicios y "
            "oferta de soporte. Volver a evaluar en 30 días.",
        )
    return (
        "Seguimiento normal",
        "No gastar incentivo de retención todavía. Mantener la comunicación habitual y "
        "revisar si aparece una señal nueva.",
    )


def gauge_figure(probability: float, threshold: float, title: str, color: str):
    low_end = 0.6 * threshold * 100
    high_start = threshold * 100
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": title, "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickformat": ".0f", "ticksuffix": "%"},
                "bar": {"color": color, "thickness": 0.35},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, low_end], "color": "#DCFCE7"},
                    {"range": [low_end, high_start], "color": "#FEF3C7"},
                    {"range": [high_start, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0B2545", "width": 3},
                    "thickness": 0.85,
                    "value": high_start,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=245,
        margin=dict(l=12, r=12, t=48, b=8),
    )
    return fig


def model_probabilities(features_df: pd.DataFrame) -> dict:
    return {
        name: float(model.predict_proba(features_df)[0, 1])
        for name, model in MODELS.items()
    }


def test_probabilities() -> dict:
    X_test = TEST[FEATURE_ORDER]
    return {
        name: model.predict_proba(X_test)[:, 1]
        for name, model in MODELS.items()
    }


def metric_table():
    table = pd.DataFrame(METRICS["modelos"]).set_index("modelo")
    return table[
        [
            "umbral", "accuracy", "precision_churn", "recall_churn",
            "f1_churn", "f1_macro", "roc_auc", "pr_auc", "tiempo_entrenamiento_s",
        ]
    ].rename(
        columns={
            "umbral": "Umbral",
            "accuracy": "Accuracy",
            "precision_churn": "Precisión churn",
            "recall_churn": "Recall churn",
            "f1_churn": "F1 churn",
            "f1_macro": "F1 macro",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "tiempo_entrenamiento_s": "Tiempo (s)",
        }
    )


def load_example(kind: str):
    if kind == "high":
        values = {
            "gender": "Female", "senior": 0, "partner": "No", "dependents": "No",
            "tenure": 3, "phone": "Yes", "multiple": "No", "internet": "Fiber optic",
            "security": "No", "backup": "No", "protection": "No", "support": "No",
            "tv": "Yes", "movies": "Yes", "contract": "Month-to-month",
            "paperless": "Yes", "payment": "Electronic check",
            "monthly": 95.0, "auto_total": False, "total": 285.0,
        }
    else:
        values = {
            "gender": "Female", "senior": 0, "partner": "Yes", "dependents": "Yes",
            "tenure": 60, "phone": "Yes", "multiple": "Yes", "internet": "DSL",
            "security": "Yes", "backup": "Yes", "protection": "Yes", "support": "Yes",
            "tv": "No", "movies": "No", "contract": "Two year",
            "paperless": "No", "payment": "Bank transfer (automatic)",
            "monthly": 55.0, "auto_total": False, "total": 3300.0,
        }
    for key, value in values.items():
        st.session_state[key] = value


def sync_phone():
    if st.session_state.phone == "No":
        st.session_state.multiple = "No phone service"
    elif st.session_state.multiple == "No phone service":
        st.session_state.multiple = "No"


def sync_internet():
    services = ["security", "backup", "protection", "support", "tv", "movies"]
    if st.session_state.internet == "No":
        for key in services:
            st.session_state[key] = "No internet service"
    else:
        for key in services:
            if st.session_state[key] == "No internet service":
                st.session_state[key] = "No"


# Estado inicial
DEFAULTS = {
    "gender": "Female", "senior": 0, "partner": "No", "dependents": "No",
    "tenure": 24, "phone": "Yes", "multiple": "No", "internet": "DSL",
    "security": "Yes", "backup": "No", "protection": "Yes", "support": "No",
    "tv": "No", "movies": "No", "contract": "One year",
    "paperless": "Yes", "payment": "Credit card (automatic)",
    "monthly": 65.0, "auto_total": True, "total": 1560.0,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>📊 Simulador de churn y retención</h1>
      <p>Ingresa el perfil de un cliente, compara los tres modelos entrenados y traduce la probabilidad en una acción comercial concreta.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Sobre esta app")
    st.markdown(
        "Herramienta de **simulación para toma de decisiones**. No reentrena modelos: "
        "carga los pipelines entrenados y predice en tiempo real."
    )
    st.divider()
    st.markdown(
        f"**Mejor modelo:** {BEST_MODEL}  \n"
        f"**Tasa base de churn:** {BASE_RATE:.1%}  \n"
        f"**Clientes en prueba:** {len(TEST):,}"
    )
    st.divider()
    st.caption(
        "Los datos son históricos y públicos. El modelo prioriza campañas; no decide "
        "cancelaciones automáticas."
    )

tab_sim, tab_compare, tab_business, tab_factors = st.tabs(
    ["🎯 Simulador de cliente", "📊 Comparativa de modelos", "💼 Lectura de negocio", "🧠 Factores y proyecto"]
)


# ---------------------------------------------------------------------------
# 1. Simulador
# ---------------------------------------------------------------------------
with tab_sim:
    st.subheader("Perfil del cliente")
    st.caption("El resultado se actualiza al cambiar cualquier campo. Usa los ejemplos para una demo rápida.")

    e1, e2, _ = st.columns([1, 1, 2])
    e1.button("Cliente de alto riesgo", on_click=load_example, args=("high",), width="stretch")
    e2.button("Cliente de bajo riesgo", on_click=load_example, args=("low",), width="stretch")

    st.markdown("#### Perfil")
    c1, c2, c3, c4 = st.columns(4)
    gender = c1.selectbox("Género", ["Female", "Male"], key="gender")
    senior = c2.selectbox("Adulto mayor", [0, 1], key="senior")
    partner = c3.selectbox("Pareja", ["No", "Yes"], key="partner")
    dependents = c4.selectbox("Dependientes", ["No", "Yes"], key="dependents")

    st.markdown("#### Servicios")
    c1, c2, c3 = st.columns(3)
    phone = c1.selectbox("Teléfono", ["Yes", "No"], key="phone", on_change=sync_phone)
    multiple_options = ["No phone service"] if phone == "No" else ["Yes", "No"]
    multiple = c2.selectbox(
        "Múltiples líneas",
        multiple_options,
        key="multiple",
        disabled=phone == "No",
    )
    internet = c3.selectbox("Internet", ["DSL", "Fiber optic", "No"], key="internet", on_change=sync_internet)

    service_options = ["No internet service"] if internet == "No" else ["Yes", "No"]
    service_disabled = internet == "No"
    c1, c2, c3 = st.columns(3)
    security = c1.selectbox("Seguridad en línea", service_options, key="security", disabled=service_disabled)
    backup = c2.selectbox("Respaldo en línea", service_options, key="backup", disabled=service_disabled)
    protection = c3.selectbox("Protección de dispositivos", service_options, key="protection", disabled=service_disabled)
    c1, c2, c3 = st.columns(3)
    support = c1.selectbox("Soporte técnico", service_options, key="support", disabled=service_disabled)
    tv = c2.selectbox("Streaming TV", service_options, key="tv", disabled=service_disabled)
    movies = c3.selectbox("Streaming películas", service_options, key="movies", disabled=service_disabled)

    st.markdown("#### Contrato y facturación")
    c1, c2, c3 = st.columns(3)
    contract = c1.selectbox("Contrato", ["Month-to-month", "One year", "Two year"], key="contract")
    paperless = c2.selectbox("Facturación electrónica", ["No", "Yes"], key="paperless")
    payment = c3.selectbox(
        "Método de pago",
        ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
        key="payment",
    )

    st.markdown("#### Económico")
    c1, c2 = st.columns(2)
    tenure = c1.slider("Antigüedad (meses)", 0, 72, key="tenure")
    monthly = c2.slider("Cargo mensual", 0.0, 150.0, step=1.0, key="monthly")

    auto_total = st.checkbox("Calcular cargo total automáticamente", key="auto_total")
    if auto_total:
        total = monthly * max(tenure, 1) if tenure > 0 else MEDIAN_TOTAL
        st.caption(
            f"Cargo total estimado: **{total:,.2f}**"
            + (" (se usa la mediana porque la antigüedad es 0)" if tenure == 0 else "")
        )
    else:
        total = st.number_input("Cargo total acumulado", min_value=0.0, max_value=20000.0, step=10.0, key="total")

    raw = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }])
    features = build_features(raw)
    probabilities = model_probabilities(features)

    st.divider()
    st.markdown("### Resultado de los tres modelos")
    st.caption(
        "Cada modelo usa su propio umbral, calculado en validación. El ⭐ marca el mejor modelo por F1 macro. "
        "La banda de riesgo se define con el modelo que elijas abajo."
    )

    cols = st.columns(3)
    for col, (name, probability) in zip(cols, probabilities.items()):
        row = METRICS_BY_MODEL[name]
        threshold = row["umbral"]
        band, _ = band_for(probability, threshold)
        color = MODEL_COLORS.get(name, "#2E86AB")
        with col:
            with st.container(border=True):
                st.markdown(f"#### {name} {'⭐' if name == BEST_MODEL else ''}")
                st.plotly_chart(
                    gauge_figure(probability, threshold, "Probabilidad de churn", color),
                    width="stretch",
                    key=f"gauge_sim_{name}",
                )
                c1, c2 = st.columns(2)
                c1.metric("Probabilidad", f"{probability:.1%}")
                c2.metric("Umbral", f"{threshold:.1%}")
                verdict = "Abandona" if probability >= threshold else "Permanece"
                st.markdown(f"**Veredicto:** {verdict}")
                st.markdown(f"**Banda de riesgo:** {band}")

    selected = st.selectbox(
        "Modelo que define la banda y la acción",
        list(MODELS.keys()),
        index=list(MODELS.keys()).index(BEST_MODEL),
        help="Por defecto se usa el mejor modelo por F1 macro. Puedes cambiarlo para comparar criterios.",
    )
    selected_probability = probabilities[selected]
    selected_threshold = METRICS_BY_MODEL[selected]["umbral"]
    selected_band, selected_css = band_for(selected_probability, selected_threshold)
    action_title, action_text = action_for(selected_band)

    st.markdown(
        f"""
        <div class="callout {selected_css}">
          <b>{selected} · Riesgo {selected_band.lower()} ({selected_probability:.1%}).</b><br>
          <b>{action_title}.</b> {action_text}<br>
          <span class="small">La tasa base de churn es {BASE_RATE:.1%}. Este perfil está
          {selected_probability / BASE_RATE:.1f} veces por encima de esa base.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Variables que construyó la app"):
        st.caption(
            "El formulario captura datos crudos. La app calcula estas 28 variables con la misma "
            "lógica del notebook antes de pasarlas al pipeline."
        )
        st.dataframe(
            features.T.rename(columns={0: "valor"}).astype(str),
            width="stretch",
        )


# ---------------------------------------------------------------------------
# 2. Comparativa
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Comparativa de los tres modelos")
    st.caption(
        "Misma división de datos, mismo preprocesamiento y umbral elegido en validación. "
        "La métrica principal es F1 macro; para negocio importa además el recall de churn."
    )

    table = metric_table()
    st.dataframe(
        table.style.format(
            {
                "Umbral": "{:.1%}",
                "Accuracy": "{:.1%}",
                "Precisión churn": "{:.1%}",
                "Recall churn": "{:.1%}",
                "F1 churn": "{:.3f}",
                "F1 macro": "{:.3f}",
                "ROC-AUC": "{:.3f}",
                "PR-AUC": "{:.3f}",
                "Tiempo (s)": "{:.2f}",
            }
        ),
        width="stretch",
    )

    fig = go.Figure()
    for metric in ["F1 macro", "Recall churn", "ROC-AUC"]:
        fig.add_trace(go.Bar(name=metric, x=table.index, y=table[metric]))
    fig.update_layout(
        barmode="group",
        template="plotly_white",
        height=380,
        yaxis_title="Valor",
        yaxis_range=[0, 1],
        legend_title="Métrica",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, width="stretch", key="bar_compare")

    probabilities_test = test_probabilities()
    y_test = TEST["y_real"].values

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Curvas ROC")
        fig_roc = go.Figure()
        for name, proba in probabilities_test.items():
            fpr, tpr, _ = roc_curve(y_test, proba)
            auc = roc_auc_score(y_test, proba)
            fig_roc.add_trace(
                go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc:.3f})")
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar", line=dict(dash="dash", color="#64748B"))
        )
        fig_roc.update_layout(
            template="plotly_white",
            height=380,
            xaxis_title="Falsos positivos",
            yaxis_title="Verdaderos positivos",
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_roc, width="stretch", key="roc_compare")

    with c2:
        st.markdown("#### Curvas precisión-recall")
        fig_pr = go.Figure()
        for name, proba in probabilities_test.items():
            precision, recall, _ = precision_recall_curve(y_test, proba)
            ap = average_precision_score(y_test, proba)
            fig_pr.add_trace(
                go.Scatter(x=recall, y=precision, mode="lines", name=f"{name} (PR-AUC {ap:.3f})")
            )
        fig_pr.update_layout(
            template="plotly_white",
            height=380,
            xaxis_title="Recall de churn",
            yaxis_title="Precisión de churn",
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_pr, width="stretch", key="pr_compare")

    st.markdown("#### Matrices de confusión")
    cm_cols = st.columns(3)
    for col, name in zip(cm_cols, MODELS.keys()):
        row = METRICS_BY_MODEL[name]
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            labels=dict(x="Predicción", y="Real"),
            x=["Permanece", "Abandona"],
            y=["Permanece", "Abandona"],
            color_continuous_scale="Blues",
            title=name,
        )
        fig_cm.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
        col.plotly_chart(fig_cm, width="stretch", key=f"cm_{name}")

    st.info(
        "Lectura de negocio: la regresión logística tiene el mejor F1 macro y la brecha más pequeña "
        "entre entrenamiento y prueba. El Random Forest detecta más churners (mejor recall), pero "
        "genera más falsos positivos. Con clases desbalanceadas, accuracy engaña."
    )


# ---------------------------------------------------------------------------
# 3. Lectura de negocio
# ---------------------------------------------------------------------------
with tab_business:
    st.subheader("Lectura de negocio")
    st.caption(
        "La probabilidad no es el final: el valor está en decidir a quién contactar y cuánto cuesta. "
        "Los supuestos de costo son editables."
    )

    business_model = st.selectbox(
        "Modelo para la curva de ganancia",
        list(MODELS.keys()),
        index=list(MODELS.keys()).index(BEST_MODEL),
        key="business_model",
    )
    proba = probabilities_test[business_model]
    order = np.argsort(proba)[::-1]
    y_sorted = y_test[order]
    cumulative = np.cumsum(y_sorted) / y_sorted.sum()
    x_axis = np.arange(1, len(cumulative) + 1) / len(cumulative)

    fig_gain = go.Figure()
    fig_gain.add_trace(
        go.Scatter(x=x_axis * 100, y=cumulative * 100, mode="lines", name="Modelo", line=dict(color="#2E86AB", width=3))
    )
    fig_gain.add_trace(
        go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Azar", line=dict(dash="dash", color="#64748B"))
    )
    fig_gain.update_layout(
        template="plotly_white",
        height=400,
        xaxis_title="% de clientes contactados (ordenados por riesgo)",
        yaxis_title="% de churners capturados",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_gain, width="stretch", key="gain_curve")

    rows = []
    for pct in [0.10, 0.20, 0.30, 0.50]:
        k = int(len(y_sorted) * pct)
        captured = int(y_sorted[:k].sum())
        rows.append(
            {
                "% contactado": f"{pct:.0%}",
                "Clientes contactados": k,
                "Churners capturados": captured,
                "% de churners": captured / int(y_sorted.sum()),
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format({"% de churners": "{:.1%}"}),
        width="stretch",
    )

    st.markdown("### Calculadora de campaña")
    st.caption("Supuestos editables: no son resultados del modelo, son una estimación para discutir con negocio.")
    c1, c2, c3 = st.columns(3)
    cost_action = c1.number_input("Costo por acción de retención", min_value=0.0, value=10.0, step=1.0)
    monthly_value = c2.number_input("Valor mensual promedio de un cliente", min_value=0.0, value=50.0, step=5.0)
    pct_contact = c3.slider("% de clientes a contactar", 5, 100, 20, step=5)

    k = int(len(y_sorted) * pct_contact / 100)
    captured = int(y_sorted[:k].sum())
    cost = k * cost_action
    protected = captured * monthly_value
    roi = protected / cost if cost > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clientes contactados", f"{k:,}")
    m2.metric("Churners capturados", f"{captured:,}")
    m3.metric("Costo de campaña", f"{cost:,.0f}")
    m4.metric("Ingreso mensual protegido", f"{protected:,.0f}", help=f"Retorno estimado: {roi:.1f}× el costo")

    st.caption(
        f"Con {pct_contact}% de la base contactada se capturan {captured} de los "
        f"{int(y_sorted.sum())} churners del conjunto de prueba. El ingreso protegido supone que "
        "la acción evita la fuga de todos los capturados; es un techo, no una garantía."
    )


# ---------------------------------------------------------------------------
# 4. Factores y proyecto
# ---------------------------------------------------------------------------
with tab_factors:
    st.subheader("Factores de riesgo y sobre el proyecto")

    st.markdown("#### Variables más importantes")
    top = IMPORTANCE.head(15).sort_values("importancia")
    fig_imp = px.bar(
        top,
        x="importancia",
        y="variable",
        orientation="h",
        labels={"importancia": "Importancia", "variable": "Variable"},
        color_discrete_sequence=["#2E86AB"],
    )
    fig_imp.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_imp, width="stretch", key="importance")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Hallazgos del EDA")
        st.markdown(
            "- El churn se concentra en contratos **mes a mes**.\n"
            "- El pago con **cheque electrónico** aparece asociado al abandono.\n"
            "- La **antigüedad baja** es una etapa crítica: los primeros meses pesan.\n"
            "- La **fibra óptica** tiene más churn que DSL, probablemente por precio y competencia.\n"
            "- El dataset está desbalanceado: 26,5 % de churn."
        )
    with c2:
        st.markdown("#### Pipeline")
        st.markdown(
            "**Datos → limpieza → 9 features de negocio → 3 modelos → evaluación → app.**\n\n"
            "El preprocesamiento (imputación, one-hot y escalado) vive dentro de cada pipeline. "
            "El umbral se elige en validación, nunca en prueba."
        )

    st.markdown("#### Limitaciones")
    st.markdown(
        "- Una sola tabla y un solo corte: no hay validación temporal.\n"
        "- No integra fuentes externas ni historial de interacciones.\n"
        "- La importancia de variables no prueba causalidad.\n"
        "- El modelo prioriza campañas; no decide cancelaciones automáticas.\n"
        "- En el plan gratuito, Streamlit “duerme” la app cuando no se usa."
    )

    st.markdown("#### Créditos")
    st.markdown(
        "**Grupo 7:** Marlio Darío Damián Torres · María Fernanda Echeverri Díaz · "
        "Álvaro Javier Hernández Nieto · Yeferson Payares Ayala · Yeferson Tamayo  \n"
        "**Docente:** Hamilton Rivera Flor  \n"
        "**Programa:** Especialización en Inteligencia Artificial — CUN"
    )
    st.markdown(
        "**Repositorio:** https://github.com/iamktagencia01/aca1-telco-churn  \n"
        "**Dataset:** IBM Sample Data Sets. (2018). Telco Customer Churn. Kaggle."
    )


st.divider()
st.caption(
    "ACA 1 · Aprendizaje Automático · CUN · Modelo entrenado con datos históricos. "
    "La decisión final siempre es del equipo de retención."
)
