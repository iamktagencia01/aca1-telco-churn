# Despliegue de la app en Streamlit Community Cloud

**Requisito:** cuenta de GitHub con el repositorio del proyecto y cuenta en Streamlit Community Cloud (se entra con GitHub).

## 1. Crear el repositorio en GitHub

1. Entrar a https://github.com/new
2. Nombre sugerido: `aca1-telco-churn`
3. Visibilidad: **Public** (Streamlit Community Cloud gratis requiere repositorio público).
4. No agregar README ni .gitignore desde GitHub; ya vienen en la carpeta.

## 2. Subir el proyecto

Desde esta carpeta:

```bash
git init
git add .
git commit -m "ACA 1 — Telco Customer Churn"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/aca1-telco-churn.git
git push -u origin main
```

Si GitHub pide autenticación, usar un token personal o GitHub Desktop. No compartir el token por chat.

## 3. Desplegar en Streamlit

1. Entrar a https://share.streamlit.io
2. Iniciar sesión con GitHub.
3. Clic en **Create app**.
4. Configurar:
   - **Repository:** `TU_USUARIO/aca1-telco-churn`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Clic en **Deploy**.
6. Esperar la instalación de dependencias (2–5 minutos).
7. Copiar la URL pública, por ejemplo:
   `https://aca1-telco-churn.streamlit.app`

## 4. Verificar después del despliegue

- [ ] La app abre sin errores.
- [ ] La pestaña de predicción devuelve una probabilidad.
- [ ] La pestaña de comparación muestra los tres modelos.
- [ ] La pestaña de datos muestra las métricas y la fuente.
- [ ] La URL queda registrada en `README.md` y en el póster.

## 5. Problemas frecuentes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError: src` | Falta `src/__init__.py` o se subió otra carpeta como raíz | Verificar que `app.py`, `src/`, `models/` y `artifacts/` estén en la raíz del repo |
| Error al cargar el `.pkl` | Versión distinta de scikit-learn | Usar las versiones exactas de `requirements.txt` |
| La app “duerme” | Plan gratuito de Streamlit | Abrir la URL antes de la sustentación para despertarla |
| No encuentra `data/telco_clean.csv` | Falta la carpeta `data/` en el repo | Incluirla en el commit |
| El repo supera el límite | `.pkl` pesados | Se puede excluir `models/random_forest.pkl`; la app usa `best_model.pkl` |

## 6. Si KID debe hacer el push

Este entorno no tiene GitHub conectado. Para que KID pueda subir el repositorio:

1. Abrir **Settings → Agents → Tools → GitHub**.
2. Conectar la cuenta.
3. Autorizar el acceso al repositorio.
4. Avisar a KID con el nombre exacto del repositorio.

Nunca enviar tokens o contraseñas por el chat.

<!-- project: path:/home/marlio-damian/.openclaw/workspace -->
