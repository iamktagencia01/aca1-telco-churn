# ACA 1 — Telco Customer Churn

Aplicación de simulación para toma de decisiones sobre retención de clientes.

**Materia:** Aprendizaje Automático · Especialización en Inteligencia Artificial — CUN  
**Grupo 7:** Marlio Darío Damián Torres · María Fernanda Echeverri Díaz · Álvaro Javier Hernández Nieto · Yeferson Payares Ayala · Yeferson Tamayo  
**Docente:** Hamilton Rivera Flor

## Qué hace

La app carga tres pipelines entrenados y permite simular el riesgo de churn de un cliente. No reentrena modelos: predice en tiempo real con los artefactos exportados por el notebook.

### Secciones

1. **Simulador de cliente (abre por defecto).** Formulario agrupado por perfil, servicios, contrato y economía. Incluye ejemplos de alto y bajo riesgo, dependencias entre servicios, estimación de `TotalCharges` y resultado de los **tres modelos en paralelo**, cada uno con su propio umbral. La banda de riesgo y la acción se definen con el modelo seleccionado.
2. **Comparativa de modelos.** Tabla de métricas, barras comparativas, curvas ROC y precisión-recall calculadas desde `test_predictions.csv`, y matrices de confusión.
3. **Lectura de negocio.** Curva de ganancia acumulada, captura de churners al 10/20/30/50 % y calculadora de campaña con supuestos editables.
4. **Factores y proyecto.** Importancia de variables, hallazgos del EDA, pipeline, limitaciones y créditos.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Interfaz Streamlit |
| `features.py` | Ingeniería de características idéntica a la del notebook |
| `requirements.txt` | Dependencias fijadas |
| `.streamlit/config.toml` | Tema visual |
| `models/` | `logistica.pkl`, `random_forest.pkl`, `mlp.pkl`, `best_model.pkl` |
| `artifacts/` | `metrics.json`, `feature_importance.csv`, `test_predictions.csv` |
| `data/telco_clean.csv` | Dataset limpio para la app |

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Desplegar en Streamlit Community Cloud

1. Crear un repositorio público con el contenido de esta carpeta en la raíz.
2. Entrar a https://share.streamlit.io con GitHub.
3. **Create app** → seleccionar el repositorio → rama `main` → archivo `app.py`.
4. **Deploy**.

## Dataset

IBM Sample Data Sets. (2018). *Telco Customer Churn* [Conjunto de datos]. Kaggle.  
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Nota técnica

Los `.pkl` fueron entrenados con `scikit-learn==1.9.1`. Las versiones de `requirements.txt` están fijadas para evitar incompatibilidades al deserializar los pipelines.
