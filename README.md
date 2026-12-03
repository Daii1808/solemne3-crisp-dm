# Predicción de intención de compra en e-commerce — CRISP-DM (Grupo 1)

Proyecto grupal de Ciencia de Datos sobre el dataset **Online Shoppers Purchasing Intention** (UCI Machine Learning Repository, `SEED = 1`), desplegado en un dashboard interactivo con **Streamlit + Plotly**.

**App pública:** [https://solemne3-crisp-dm.streamlit.app](https://solemne3-crisp-dm.streamlit.app)

---

## Resumen de resultados en prueba (`data/test.csv`, `n = 2.935`, umbral `0,48`)

- **Modelo seleccionado:** `RandomForestClassifier` balanceado (`n_estimators=150`, `min_samples_leaf=5`, `random_state=1`), empaquetado junto a la codificación One-Hot y las 3 variables conductuales creadas con IA (`Avg_Product_Duration`, `Product_Page_Ratio`, `Exit_Minus_Bounce`) en `models/pipeline_final.joblib`.
- **Métricas en prueba:** `F1-Score = 0,6809` (meta `≥ 0,62`) · `Recall = 0,7664` (meta `≥ 0,65`) · `Precisión = 0,6126` · `PR-AUC = 0,7335` · `ROC-AUC = 0,9266` · `Exactitud = 0,8879`.
- **Matriz de confusión:** `TN = 2.255` · `FP = 222` · `FN = 107` · `TP = 351`.
- **Hallazgo comercial:** focalizar incentivos en el `19,52 %` del tráfico con probabilidad `≥ 0,48` (`573` sesiones) captura el `76,64 %` de las compras totales (`Lift = 3,93×` sobre la tasa base de `15,60 %`), diferenciando cupón en el tramo *Alta* (`0,48–0,75`) y recordatorio sin descuento en *Muy Alta* (`≥ 0,75`).

---

## Estructura del repositorio

```text
solemne3-crisp-dm/
├── data/
│   ├── dataset.csv            # Dataset UCI original (12.330 × 18)
│   ├── train.csv              # Conjunto de entrenamiento depurado (6.848 × 18, SEED=1)
│   └── test.csv               # Conjunto de prueba reservado (2.935 × 18, SEED=1)
├── notebooks/
│   └── Cuaderno1_Proyecto_Grupo1.ipynb  # Cuaderno completo ejecutado (celdas 1 a 18, SEED=1)
├── models/
│   ├── pipeline_final.joblib  # Pipeline completo (17 vars crudas -> 71 vars -> RandomForest)
│   └── metricas.json          # Métricas en prueba, matriz, importancias, tramos y hallazgo
├── app/
│   ├── app.py                 # Interfaz principal del dashboard (Streamlit + Plotly)
│   └── utils.py               # Preprocesador, validación robusta de entradas y predicción
├── docs/
│   ├── revision_ia.md         # Criterio 8: consulta, respuesta y evaluación crítica con IA
│   └── contribuciones.md      # Anexo C: contribuciones por integrante y declaración de IA
├── requirements.txt           # Dependencias fijadas para ejecución local y Streamlit Cloud
└── README.md
```

## Equipo y roles

| Integrante | Rol CRISP-DM | Secciones | Entregables principales |
|---|---|---|---|
| **Emilia Osorio** | Integrante 1 | 1 y 2 | Problema, criterio de éxito, EDA, calidad de datos y muestra 80 % |
| **Yulissa Ulloa** | Integrante 2 | 3 y 4 | Limpieza, One-Hot, PCA, 3 variables IA, validación CV=5 y modelos |
| **Carlos Ramos** | Integrante 3 | 5, 6 y 7 | Evaluación en prueba, importancia Gini, sensibilidad y propuesta comercial |
| **Daniel Matus** | Integrante 4 | 8 y 9 | Revisión crítica con IA, pipeline productivo, dashboard público y repositorio |

---

## Ejecutar localmente

Requisitos: **Python 3.11 a 3.13** y Git.

```bash
# 1. Clonar el repositorio
git clone https://github.com/Daii1808/solemne3-crisp-dm.git
cd solemne3-crisp-dm

# 2. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Instalar dependencias exactas (incluye scikit-learn==1.9.1)
pip install -r requirements.txt

# 4. Iniciar el dashboard desde la raíz del repositorio
streamlit run app/app.py
```

La aplicación abrirá en `http://localhost:8501`.

---

## Funcionalidades del dashboard (Criterio 9)

| Pestaña | Contenido | Requisito |
|---|---|---|
| **Resumen** | Contexto comercial, usuario, decisión, fuente UCI, hallazgo con Lift `3,93×` y KPIs globales | 9.6 |
| **Exploración** | Filtro multiselección por segmento (`VisitorType`, `Month`, etc.) y rango numérico (`PageValues`, duraciones, tasas) en barra lateral | 9.6 |
| **Modelo** | Métricas en prueba (`n = 2.935`), cumplimiento de `Recall ≥ 0,65` y `F1 ≥ 0,62`, matriz de confusión, Top 10 Gini, curva interactiva de umbral y limitaciones | 9.2 |
| **Nuevo registro** | Evaluación individual por formulario (17 variables originales) o lote CSV con recomendación por tramo comercial | 9.3 |
| **Validación transversal** | Detección de vacíos, tipos inválidos, valores fuera de rango, categorías desconocidas y columnas faltantes en CSV con alertas claras | 9.4 |
