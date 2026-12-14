# ACA 1 — Telco Customer Churn

Aplicación interactiva en Streamlit con una ruta guiada de 5 pasos para entender el churn, comparar tres modelos y simular el riesgo de un cliente con pocos datos.

**Materia:** Aprendizaje Automático · Especialización en Inteligencia Artificial — CUN  
**Grupo 7:** Marlio Darío Damián Torres · María Fernanda Echeverri Díaz · Álvaro Javier Hernández Nieto · Yeferson Payares Ayala · Yeferson Tamayo  
**Docente:** Hamilton Rivera Flor

## Qué hace

- Predice el churn de un cliente con un pipeline entrenado.
- Devuelve probabilidad, banda de riesgo y acción sugerida.
- Compara regresión logística, Random Forest y MLP.
- Muestra el dataset, la tasa de churn y las variables más importantes.

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Interfaz Streamlit |
| `src/features.py` | Ingeniería de características compartida |
| `models/best_model.pkl` | Pipeline del mejor modelo |
| `artifacts/metrics.json` | Métricas de los tres modelos |
| `artifacts/feature_importance.csv` | Importancia de variables |
| `data/telco_clean.csv` | Dataset limpio para la pestaña de datos |
| `DEPLOY.md` | Guía de despliegue en Streamlit Community Cloud |

## Dataset

IBM Sample Data Sets. (2018). *Telco Customer Churn* [Conjunto de datos]. Kaggle.  
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Despliegue

El repositorio está listo para Streamlit Community Cloud. El archivo principal es `app.py` y las dependencias están en `requirements.txt`.
