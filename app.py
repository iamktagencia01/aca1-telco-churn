"""
ACA 1 — Telco Customer Churn
Aplicación guiada en Streamlit: contexto, datos, entrenamiento, simulación y resultado explicado.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Wedge

from src.features import build_matrix, CATEGORICAL_FEATURES, NUMERIC_FEATURES

BASE = Path(__file__).parent
ASSETS = BASE / "assets" / "figures"
MODEL_PATH = BASE / "models" / "best_model.pkl"
METRICS_PATH = BASE / "artifacts" / "metrics.json"
IMPORTANCE_PATH = BASE / "artifacts" / "feature_importance.csv"
DATA_PATH = BASE / "data" / "telco_clean.csv"

st.set_page_config(
    page_title="Churn Telco — Análisis guiado",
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
  .block-container { padding-top: 1.2rem; max-width: 1180px; }
  .hero {
    background: linear-gradient(120deg, #0B2545 0%, #13315C 60%, #2E86AB 100%);
    color: #fff; padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;
  }
  .hero h1 { font-size: 2rem; margin: 0 0 6px; line-height: 1.1; }
  .hero p { color: #D7E8F2; margin: 0; font-size: 1.02rem; }
  .kpi {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 14px 16px; height: 100%;
  }
  .kpi b { display: block; font-size: 1.65rem; color: #0B2545; line-height: 1.1; }
  .kpi span { color: #64748B; font-size: .84rem; text-transform: uppercase; letter-spacing: .5px; }
  .card {
    background: #fff; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 18px 20px; height: 100%;
  }
  .card h3 { margin: 0 0 8px; color: #0B2545; font-size: 1.05rem; }
  .step { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 12px; }
  .step-num {
    background: #2E86AB; color: #fff; min-width: 28px; height: 28px;
    border-radius: 50%; text-align: center; line-height: 28px; font-weight: 700;
  }
  .flow { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 6px 0 14px; }
  .flow-box {
    background: #EAF4F9; border: 1px solid #B9D9EA; border-radius: 8px;
    padding: 7px 10px; font-size: .82rem; font-weight: 600; color: #13315C;
  }
  .flow-arrow { color: #2E86AB; font-weight: 700; }
  .callout {
    background: #EAF4F9; border-left: 5px solid #2E86AB; border-radius: 10px;
    padding: 14px 16px; color: #13315C;
  }
  .risk-high { border-left: 6px solid #DC2626; background: #FEF2F2; }
  .risk-mid { border-left: 6px solid #D97706; background: #FFFBEB; }
  .risk-low { border-left: 6px solid #16A34A; background: #F0FDF4; }
  .small { color: #64748B; font-size: .88rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Carga de artefactos
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model()
metrics = load_metrics()
importance = load_importance()
data = load_data()

MODEL_NAME = metrics["mejor_modelo"]
MODEL_ROW = next(m for m in metrics["modelos"] if m["modelo"] == MODEL_NAME)
THRESHOLD = MODEL_ROW["umbral"]
BASE_RATE = metrics["dataset"]["tasa_churn"]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def risk_band(probability: float):
    if probability < 0.35:
        return "Bajo", "🟢", "#16A34A", "risk-low"
    if probability < THRESHOLD:
        return "Medio", "🟡", "#D97706", "risk-mid"
    return "Alto", "🔴", "#DC2626", "risk-high"


def service_value(internet: str, enabled: bool) -> str:
    if internet == "No":
        return "No internet service"
    return "Yes" if enabled else "No"


def complete_profile(
    contract: str,
    tenure: int,
    monthly: float,
    internet: str,
    payment: str,
    extras: list[str],
    family: bool,
    gender: str,
    senior: int,
    paperless: str,
) -> dict:
    total = monthly * max(tenure, 1)
    return {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": "Yes" if family else "No",
        "Dependents": "Yes" if family else "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "Yes" if "Múltiples líneas" in extras else "No",
        "InternetService": internet,
        "OnlineSecurity": service_value(internet, "Seguridad en línea" in extras),
        "OnlineBackup": service_value(internet, "Respaldo en línea" in extras),
        "DeviceProtection": service_value(internet, "Protección de dispositivos" in extras),
        "TechSupport": service_value(internet, "Soporte técnico" in extras),
        "StreamingTV": service_value(internet, "Streaming TV" in extras),
        "StreamingMovies": service_value(internet, "Streaming películas" in extras),
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }


def predict_probability(values: dict) -> float:
    X = build_matrix(pd.DataFrame([values]))
    return float(model.predict_proba(X)[0, 1])


def local_contributions(values: dict):
    """Aporte de cada variable al log-odds del modelo logístico."""
    prep = model.named_steps["prep"]
    clf = model.named_steps["model"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame(columns=["variable", "contribucion"])

    X = build_matrix(pd.DataFrame([values]))
    transformed = prep.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    contributions = transformed[0] * clf.coef_[0]
    names = prep.get_feature_names_out()

    def base_name(feature: str) -> str:
        raw = feature.split("__", 1)[1]
        for original in CATEGORICAL_FEATURES:
            if raw == original or raw.startswith(original + "_"):
                return original
        for original in NUMERIC_FEATURES:
            if raw == original:
                return original
        return raw

    series = pd.Series(contributions, index=[base_name(n) for n in names])
    grouped = series.groupby(level=0).sum().reset_index()
    grouped.columns = ["variable", "contribucion"]
    return grouped.reindex(
        grouped["contribucion"].abs().sort_values(ascending=False).index
    )


def gauge(probability: float):
    fig, ax = plt.subplots(figsize=(4.6, 2.55))
    ax.set_aspect("equal")
    ax.axis("off")

    # Bandas: 0-35 % verde, 35 %-umbral ámbar, umbral-100 % rojo
    bands = [
        (0.0, 0.35, "#16A34A"),
        (0.35, THRESHOLD, "#D97706"),
        (THRESHOLD, 1.0, "#DC2626"),
    ]
    for start, end, color in bands:
        ax.add_patch(
            Wedge(
                (0, 0), 1.0, 180 - end * 180, 180 - start * 180,
                width=0.30, facecolor=color, edgecolor="white", linewidth=1.5,
            )
        )
    ax.add_patch(plt.Circle((0, 0), 0.68, color="white", zorder=2))

    angle = np.deg2rad(180 - probability * 180)
    ax.plot([0, 0.72 * np.cos(angle)], [0, 0.72 * np.sin(angle)], color="#0B2545", lw=3, solid_capstyle="round")
    ax.add_patch(plt.Circle((0, 0), 0.055, color="#0B2545", zorder=5))
    ax.text(0, 0.47, f"{probability:.0%}", ha="center", va="center", fontsize=20, fontweight="bold", color="#0B2545")
    ax.text(0, 0.20, "probabilidad de churn", ha="center", va="center", fontsize=8, color="#64748B")
    ax.text(-1.02, -0.08, "0 %", fontsize=8, color="#64748B")
    ax.text(1.02, -0.08, "100 %", fontsize=8, color="#64748B", ha="right")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.15, 1.12)
    fig.tight_layout(pad=0)
    return fig


def contribution_chart(contrib: pd.DataFrame, top: int = 7):
    if contrib.empty:
        return None
    view = contrib.head(top).iloc[::-1]
    colors = ["#DC2626" if v > 0 else "#16A34A" for v in view["contribucion"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.barh(view["variable"], view["contribucion"], color=colors)
    ax.axvline(0, color="#334155", linewidth=0.8)
    ax.set_xlabel("Aporte al riesgo (log-odds)")
    ax.set_title("Qué empuja el riesgo de este cliente")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def churn_bars(data: pd.DataFrame):
    counts = data["Churn"].value_counts().rename({0: "Permanece", 1: "Abandona"})
    return counts


def contract_churn(data: pd.DataFrame):
    return data.groupby("Contract")["Churn"].mean().sort_values(ascending=False)


def hist_by_churn(data: pd.DataFrame, column: str, title: str):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for label, color, name in [(0, "#2E86AB", "Permanece"), (1, "#E4572E", "Abandona")]:
        subset = data.loc[data["Churn"] == label, column]
        ax.hist(subset, bins=25, alpha=0.62, color=color, label=name)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Clientes")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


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


def drivers(values: dict) -> list[str]:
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


# ---------------------------------------------------------------------------
# Encabezado y navegación
# ---------------------------------------------------------------------------
st.sidebar.title("📊 Churn Telco")
st.sidebar.caption("ACA 1 · Grupo 7 · CUN")
page = st.sidebar.radio(
    "Ruta guiada",
    [
        "1. Contexto",
        "2. Explorar datos",
        "3. Cómo se entrenó",
        "4. Simular cliente",
        "5. Conclusiones",
    ],
    key="page",
)
st.sidebar.divider()
st.sidebar.markdown(
    "**Modelo:** regresión logística  \n"
    f"**Umbral:** {THRESHOLD:.1%}  \n"
    f"**F1 macro:** {MODEL_ROW['f1_macro']:.3f}  \n"
    f"**Tasa base de churn:** {BASE_RATE:.1%}"
)
st.sidebar.divider()
st.sidebar.caption(
    "Los datos son históricos y públicos. El modelo prioriza campañas; no decide "
    "por sí solo sobre un cliente."
)


# ---------------------------------------------------------------------------
# Paso 1 — Contexto
# ---------------------------------------------------------------------------
if page == "1. Contexto":
    st.markdown(
        """
        <div class="hero">
          <h1>¿Qué cliente está a punto de irse?</h1>
          <p>Una ruta guiada para entender el churn, comparar tres modelos y simular el riesgo de un cliente con pocos datos.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="card">
              <h3>El problema</h3>
              <p>Una empresa de telecomunicaciones pierde ingresos cuando un cliente cancela.
              Retener cuesta menos que adquirir, pero el equipo comercial no sabe a quién llamar primero.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
              <h3>El dataset</h3>
              <p><b>Telco Customer Churn</b> de IBM: 7.043 clientes y 21 variables de perfil,
              servicios, contrato y facturación. La etiqueta es <i>Churn</i>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="card">
              <h3>La pregunta</h3>
              <p>¿Qué clientes tienen alta probabilidad de abandonar en el próximo ciclo
              y qué características explican ese riesgo?</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi"><b>{metrics["dataset"]["filas"]:,}</b><span>clientes</span></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi"><b>{BASE_RATE:.1%}</b><span>tasa de churn</span></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi"><b>3</b><span>modelos comparados</span></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi"><b>{MODEL_ROW["f1_macro"]:.3f}</b><span>F1 macro del modelo</span></div>', unsafe_allow_html=True)

    st.markdown("### Cómo usar esta app")
    steps = [
        ("1", "Explora los datos", "Mira qué variables se asocian con el abandono."),
        ("2", "Entiende el entrenamiento", "Tres modelos, una misma división y métricas comparables."),
        ("3", "Simula un cliente", "Solo 6 datos clave; el resto se completa con valores típicos."),
        ("4", "Lee el resultado", "Probabilidad, banda de riesgo, causas y acción sugerida."),
    ]
    cols = st.columns(4)
    for col, (num, title, text) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="step"><div class="step-num">{num}</div><div><b>{title}</b><br>'
                f'<span class="small">{text}</span></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="callout">
          <b>No necesitas llenar 20 campos.</b> Con contrato, antigüedad, cargo mensual,
          internet, método de pago y servicios adicionales, el modelo estima el riesgo.
          Los demás datos se completan con valores típicos y puedes ajustarlos en “Ajustes avanzados”.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Paso 2 — Explorar datos
# ---------------------------------------------------------------------------
elif page == "2. Explorar datos":
    st.markdown(
        """
        <div class="hero">
          <h1>Paso 2 · Los datos antes del modelo</h1>
          <p>Antes de entrenar, miramos dónde se concentra el abandono. Esto explica por qué el contrato y la antigüedad pesan tanto.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribución de churn")
        st.bar_chart(churn_bars(data), color="#2E86AB")
        st.caption("26,5 % de los clientes abandona. El dataset está desbalanceado.")
    with c2:
        st.subheader("Churn por tipo de contrato")
        st.bar_chart(contract_churn(data), color="#E4572E")
        st.caption("El contrato mes a mes concentra la mayor tasa de abandono.")

    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(hist_by_churn(data, "tenure", "Antigüedad por churn"))
        st.caption("Los clientes nuevos tienen más riesgo; la antigüedad protege.")
    with c2:
        st.pyplot(hist_by_churn(data, "MonthlyCharges", "Cargo mensual por churn"))
        st.caption("Los cargos altos se asocian con más abandono, sobre todo en fibra óptica.")

    st.subheader("Variables más importantes para el Random Forest")
    top = importance.head(12).sort_values("importancia")
    st.bar_chart(top.set_index("variable")["importancia"], color="#6A4C93")
    st.caption("Antigüedad, riesgo de contrato y cargo total explican gran parte de la señal.")

    st.markdown("### Lo que muestran los datos")
    st.markdown(
        "- El **contrato mes a mes** es la señal más clara: sin compromiso, el cliente se va con más facilidad.\n"
        "- La **antigüedad baja** concentra el riesgo: los primeros meses son los de mayor abandono.\n"
        "- El **pago con cheque electrónico** aparece una y otra vez entre los clientes que se van.\n"
        "- La **fibra óptica** tiene más churn que DSL, probablemente por precio y competencia.\n"
        "- El dataset está desbalanceado: por eso no usamos accuracy como métrica principal."
    )


# ---------------------------------------------------------------------------
# Paso 3 — Cómo se entrenó
# ---------------------------------------------------------------------------
elif page == "3. Cómo se entrenó":
    st.markdown(
        """
        <div class="hero">
          <h1>Paso 3 · Del dato a la predicción</h1>
          <p>Un mismo pipeline para tres modelos. Así se compara de forma justa y se evita que el resultado dependa de una división conveniente.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="flow">
          <span class="flow-box">CSV original</span><span class="flow-arrow">→</span>
          <span class="flow-box">Limpieza</span><span class="flow-arrow">→</span>
          <span class="flow-box">9 features de negocio</span><span class="flow-arrow">→</span>
          <span class="flow-box">80 / 20 estratificado</span><span class="flow-arrow">→</span>
          <span class="flow-box">3 modelos</span><span class="flow-arrow">→</span>
          <span class="flow-box">Umbral en validación</span><span class="flow-arrow">→</span>
          <span class="flow-box">Evaluación en prueba</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="card">
              <h3>Regresión logística</h3>
              <p><b>Línea base interpretable.</b> Coeficientes entendibles y <i>class_weight</i> para compensar el desbalance.
              Es el modelo que usa la app por su claridad.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
              <h3>Random Forest</h3>
              <p><b>Modelo no lineal.</b> Captura interacciones y tiene el mejor recall: detecta 75,7 % de los churners.
              Se usa como contraste y para la importancia de variables.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="card">
              <h3>MLP</h3>
              <p><b>Red neuronal.</b> Dos capas ocultas, regularización y early stopping.
              Sirve para comprobar si una red supera a los clásicos en datos tabulares pequeños.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Resultados comparativos")
    table = pd.DataFrame(metrics["modelos"]).set_index("modelo")
    view = table[["umbral", "accuracy", "precision_churn", "recall_churn", "f1_churn", "f1_macro", "roc_auc"]].rename(
        columns={
            "umbral": "Umbral",
            "accuracy": "Accuracy",
            "precision_churn": "Precisión churn",
            "recall_churn": "Recall churn",
            "f1_churn": "F1 churn",
            "f1_macro": "F1 macro",
            "roc_auc": "ROC-AUC",
        }
    )
    st.dataframe(
        view.style.format(
            {
                "Umbral": "{:.1%}",
                "Accuracy": "{:.1%}",
                "Precisión churn": "{:.1%}",
                "Recall churn": "{:.1%}",
                "F1 churn": "{:.3f}",
                "F1 macro": "{:.3f}",
                "ROC-AUC": "{:.3f}",
            }
        ),
        width="stretch",
    )
    st.caption("La métrica principal es F1 macro; para negocio importa además el recall de churn.")

    st.bar_chart(
        view[["F1 macro", "Recall churn", "ROC-AUC"]],
        color=["#2E86AB", "#E4572E", "#6A4C93"],
    )

    c1, c2 = st.columns(2)
    with c1:
        if (ASSETS / "12_roc.png").exists():
            st.image(str(ASSETS / "12_roc.png"), caption="Curvas ROC: los tres modelos quedan cerca (0,838–0,846).")
    with c2:
        if (ASSETS / "15_learning_curve_logistica.png").exists():
            st.image(
                str(ASSETS / "15_learning_curve_logistica.png"),
                caption="Curva de aprendizaje: la validación se estabiliza y la brecha es pequeña.",
            )

    st.markdown("### Por qué se eligió la regresión logística")
    st.markdown(
        "Tiene el mejor **F1 macro (0,733)**, la brecha entrenamiento-prueba más pequeña y "
        "coeficientes que se pueden explicar al área comercial. El Random Forest tiene mejor recall, "
        "así que si el objetivo es no perder ningún cliente, conviene revisarlo con un umbral más bajo."
    )

    st.markdown("### Cómo se evita el sobreajuste")
    st.markdown(
        "- División estratificada 80/20 con semilla fija.\n"
        "- El umbral se elige en un 25 % del entrenamiento, nunca en prueba.\n"
        "- El MLP usa early stopping y regularización L2.\n"
        "- El Random Forest limita hojas y divisiones mínimas.\n"
        "- Se reporta la brecha entre entrenamiento y prueba para los tres modelos."
    )


# ---------------------------------------------------------------------------
# Paso 4 — Simular cliente
# ---------------------------------------------------------------------------
elif page == "4. Simular cliente":
    st.markdown(
        """
        <div class="hero">
          <h1>Paso 4 · Simula un cliente</h1>
          <p>Solo seis decisiones. El resto se completa con valores típicos y puedes ajustarlo si lo necesitas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preset = st.radio(
        "Cargar un perfil de ejemplo",
        ["Manual", "Alto riesgo", "Riesgo medio", "Bajo riesgo"],
        horizontal=True,
    )

    presets = {
        "Alto riesgo": dict(
            contract="Month-to-month", tenure=3, monthly=95, internet="Fiber optic",
            payment="Electronic check", extras=[], family=False,
        ),
        "Riesgo medio": dict(
            contract="Month-to-month", tenure=30, monthly=75, internet="DSL",
            payment="Electronic check", extras=["Seguridad en línea", "Protección de dispositivos", "Streaming TV"],
            family=True,
        ),
        "Bajo riesgo": dict(
            contract="Two year", tenure=60, monthly=55, internet="DSL",
            payment="Bank transfer (automatic)",
            extras=["Seguridad en línea", "Respaldo en línea", "Protección de dispositivos", "Soporte técnico"],
            family=True,
        ),
    }
    defaults = presets.get(preset, presets["Riesgo medio"])
    suffix = preset.replace(" ", "_")

    with st.form("form_cliente"):
        c1, c2, c3 = st.columns(3)
        contract = c1.selectbox(
            "Tipo de contrato",
            ["Month-to-month", "One year", "Two year"],
            index=["Month-to-month", "One year", "Two year"].index(defaults["contract"]),
            key=f"contract_{suffix}",
            help="El contrato mes a mes es la señal de riesgo más fuerte.",
        )
        tenure = c2.slider(
            "Antigüedad (meses)",
            0, 72, int(defaults["tenure"]),
            key=f"tenure_{suffix}",
            help="Meses que lleva el cliente con la empresa.",
        )
        monthly = c3.slider(
            "Cargo mensual",
            0.0, 150.0, float(defaults["monthly"]), step=1.0,
            key=f"monthly_{suffix}",
            help="Cargo mensual actual. El cargo total se estima como cargo mensual × antigüedad.",
        )

        c1, c2 = st.columns(2)
        internet = c1.selectbox(
            "Servicio de internet",
            ["DSL", "Fiber optic", "No"],
            index=["DSL", "Fiber optic", "No"].index(defaults["internet"]),
            key=f"internet_{suffix}",
        )
        payment = c2.selectbox(
            "Método de pago",
            ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
            index=["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"].index(defaults["payment"]),
            key=f"payment_{suffix}",
        )

        extras = st.multiselect(
            "Servicios adicionales contratados",
            [
                "Seguridad en línea", "Respaldo en línea", "Protección de dispositivos",
                "Soporte técnico", "Streaming TV", "Streaming películas", "Múltiples líneas",
            ],
            default=defaults["extras"],
            key=f"extras_{suffix}",
            help="Más servicios suelen reducir el riesgo, salvo que encarezcan demasiado la factura.",
        )
        family = st.checkbox(
            "Tiene pareja o dependientes",
            value=defaults["family"],
            key=f"family_{suffix}",
        )

        with st.expander("Ajustes avanzados (opcional)"):
            a1, a2, a3 = st.columns(3)
            gender = a1.selectbox("Género", ["Female", "Male"], key=f"gender_{suffix}")
            senior = a2.selectbox("Adulto mayor", [0, 1], key=f"senior_{suffix}")
            paperless = a3.selectbox("Facturación electrónica", ["No", "Yes"], index=1, key=f"paperless_{suffix}")
            st.caption("El cargo total se estima automáticamente. Si quieres el valor exacto, usa el notebook.")

        submitted = st.form_submit_button("Calcular riesgo", type="primary", width="stretch")

    if submitted:
        values = complete_profile(
            contract=contract,
            tenure=tenure,
            monthly=monthly,
            internet=internet,
            payment=payment,
            extras=extras,
            family=family,
            gender=gender,
            senior=senior,
            paperless=paperless,
        )
        probability = predict_probability(values)
        contrib = local_contributions(values)
        st.session_state["result"] = {
            "values": values,
            "probability": probability,
            "contrib": contrib,
        }

    result = st.session_state.get("result")
    if result:
        values = result["values"]
        probability = result["probability"]
        contrib = result["contrib"]
        band, icon, color, css_class = risk_band(probability)
        title, action = action_for(band)

        st.divider()
        st.markdown(f"### Resultado: {icon} riesgo {band.lower()}")
        c1, c2, c3 = st.columns([1.1, 1, 1.3])
        with c1:
            st.metric("Probabilidad de churn", f"{probability:.1%}")
        with c2:
            st.metric("Banda de riesgo", f"{icon} {band}")
        with c3:
            st.metric(
                "Decisión con umbral",
                "Abandona" if probability >= THRESHOLD else "Permanece",
                help=f"El umbral del modelo es {THRESHOLD:.1%}. La banda describe el nivel de riesgo; la decisión binaria usa ese corte.",
            )

        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.pyplot(gauge(probability))
        with c2:
            st.markdown(
                f"""
                <div class="card {css_class}">
                  <h3>{icon} Riesgo {band.lower()}</h3>
                  <p><b>Qué significa:</b> la tasa base de churn es {BASE_RATE:.1%}. Este perfil está
                  {probability / BASE_RATE:.1f} veces por encima de esa base.</p>
                  <p><b>Qué hacer:</b> {action}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Por qué el modelo da este resultado")
        fig = contribution_chart(contrib)
        if fig is not None:
            st.pyplot(fig)
        else:
            st.info("Este modelo no expone coeficientes; revisa la importancia global de variables.")

        st.markdown("**Señales del perfil:**")
        for signal in drivers(values):
            st.markdown(f"- {signal}")

        st.markdown("#### Cómo se calculó")
        st.markdown(
            f"""
            <div class="flow">
              <span class="flow-box">Perfil del cliente</span><span class="flow-arrow">→</span>
              <span class="flow-box">Limpieza y 9 features</span><span class="flow-arrow">→</span>
              <span class="flow-box">One-hot + escalado</span><span class="flow-arrow">→</span>
              <span class="flow-box">Regresión logística</span><span class="flow-arrow">→</span>
              <span class="flow-box">Probabilidad {probability:.1%}</span><span class="flow-arrow">→</span>
              <span class="flow-box">Umbral {THRESHOLD:.1%}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "El gráfico de aportes muestra cuánto suma o resta cada variable al log-odds del modelo. "
            "No es una causalidad: es la contribución dentro de este modelo."
        )


# ---------------------------------------------------------------------------
# Paso 5 — Conclusiones
# ---------------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="hero">
          <h1>Paso 5 · Qué aprendimos</h1>
          <p>El valor no está en el algoritmo más complejo, sino en preparar bien el dato y traducir la probabilidad en una decisión.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="card">
              <h3>Conclusiones</h3>
              <ul>
                <li>El contrato mes a mes y la antigüedad baja son las señales más fuertes.</li>
                <li>La regresión logística gana en F1 macro y es la más fácil de explicar.</li>
                <li>El Random Forest detecta más churners, pero con más falsos positivos.</li>
                <li>El MLP no supera a los clásicos en datos tabulares pequeños.</li>
                <li>El umbral es una decisión de negocio, no un valor sagrado.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
              <h3>Limitaciones</h3>
              <ul>
                <li>Una sola empresa y un solo corte: no hay validación temporal.</li>
                <li>Es una tabla única; no integra fuentes externas.</li>
                <li>El modelo prioriza campañas; no decide de forma automática.</li>
                <li>La importancia de variables no prueba causalidad.</li>
                <li>El plan gratuito de Streamlit “duerme” la app cuando no se usa.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Enlaces del proyecto")
    st.markdown(
        "- **Repositorio:** https://github.com/iamktagencia01/aca1-telco-churn\n"
        "- **App Streamlit:** _[completar después del despliegue]_\n"
        "- **Video:** _[completar después de la grabación]_\n"
        "- **Póster:** `documentos/poster.pdf` en la entrega"
    )

    st.info(
        "Si el equipo comercial usa esta app, debe acompañar cada predicción con una acción "
        "concreta y medir el resultado de la campaña con un grupo de control."
    )


st.divider()
st.caption(
    "ACA 1 · Aprendizaje Automático · CUN · Docente: Hamilton Rivera Flor · "
    "Grupo 7: Marlio Damián · María Fernanda Echeverri · Álvaro Hernández · Yeferson Payares · Yeferson Tamayo"
)
