# Solemne III — Ciencia de Datos con CRISP-DM

Proyecto grupal que aplica la metodología CRISP-DM sobre un dataset de UCI y publica los resultados en un dashboard interactivo hecho con **Streamlit + Plotly**.

**App pública:** _pendiente de publicar en Streamlit Community Cloud_ <!-- reemplazar por https://<app>.streamlit.app -->

> Mientras el equipo no suba los datos y el modelo, la app funciona en **modo demostración** con datos sintéticos. Se cambia sola a los resultados reales cuando aparecen los archivos del contrato de entrega.

---

## Estructura del repositorio

```
solemne3-crisp-dm/
├── data/                  # dataset.csv, train.csv (80 %) y test.csv (20 %)
├── notebooks/
│   ├── 01_datos.ipynb     # Problema, EDA, gráficos y split 80/20
│   ├── 02_modelado.ipynb  # Preparación, PCA, variables con IA y modelos
│   └── 03_evaluacion.ipynb# Métricas en test, criterio de éxito y hallazgo
├── models/                # pipeline_final.joblib y metricas.json
├── app/
│   ├── app.py             # Dashboard (Streamlit + Plotly)
│   └── utils.py           # Semilla, carga de archivos, validación y predicción
├── docs/                  # revision_ia.md y contribuciones.md
├── requirements.txt
└── README.md
```

## Responsables por archivo

| Integrante | Criterios (pts) | Archivos a cargo |
|---|---|---|
| **Integrante 1** | 1 y 2 (25) | `data/dataset.csv`, `data/train.csv`, `data/test.csv`, `notebooks/01_datos.ipynb` |
| **Integrante 2** | 3 y 4 (30) | `notebooks/02_modelado.ipynb`, `models/pipeline_final.joblib`, `crear_variables_ia()` en `app/utils.py` |
| **Integrante 3** | 5, 6 y 7 (24) | `notebooks/03_evaluacion.ipynb`, `models/metricas.json` |
| **Integrante 4** | 8 y 9 (21) | `app/app.py`, `app/utils.py`, `docs/revision_ia.md`, `README.md`, `requirements.txt` |

---

## Contrato de entrega

### Semilla común
La semilla se define **una sola vez** en [`app/utils.py`](app/utils.py):

```python
NUMERO_DE_GRUPO: int = 0   # reemplazar por el número de grupo
```

Los cuadernos la leen con `utils.SEMILLA` (ver la primera celda de código de cada cuaderno), así que todos usan el mismo `random_state`.

### `models/pipeline_final.joblib` — Integrante 2
- Un único `Pipeline` de scikit-learn con **preprocesamiento + modelo ganador**, ajustado **solo con `train.csv`**.
- Recibe las columnas **originales** de `train.csv` (sin la variable objetivo).
- Las variables nuevas con IA se calculan dentro del pipeline con `FunctionTransformer(utils.crear_variables_ia)`. Cualquier función o clase propia debe estar en `app/utils.py`, no en el cuaderno; si no, la app no puede cargar el archivo.
- Exportar con **scikit-learn 1.9.1** (la versión de `requirements.txt`).

### `models/metricas.json` — Integrante 3
Lo genera la última celda de `03_evaluacion.ipynb`. Estructura:

```json
{
  "proyecto": {
    "titulo": "", "pregunta": "", "contexto": "", "usuario": "", "decision": "",
    "fuente_nombre": "", "fuente_url": "", "datos_sinteticos": "No",
    "variable_objetivo": "", "clase_positiva": "", "tecnica": "clasificacion",
    "unidades": {}
  },
  "modelo": { "nombre": "", "linea_base": "", "cuaderno_celda": "Cuaderno 3, celda X", "umbral_decision": 0.5 },
  "metricas_test": { "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.0 },
  "criterio_exito": { "metrica": "recall", "umbral": 0.0, "valor": 0.0, "cumple": "Sí", "justificacion": "" },
  "matriz_confusion": { "etiquetas": ["no", "yes"], "valores": [[0, 0], [0, 0]] },
  "importancia_variables": { "variables": [], "valores": [], "metodo": "" },
  "hallazgo": { "texto": "", "implicacion": "", "cuaderno_celda": "Cuaderno 3, celda X" },
  "interpretacion": "",
  "limitaciones": ["", "", ""],
  "n_test": 0
}
```

- `tecnica` admite `clasificacion`, `agrupamiento` o `asociacion`. En asociación, agregar `"reglas": [{"antecedentes": [], "consecuentes": [], "soporte": 0, "confianza": 0, "lift": 0}]`.
- Las claves que falten aparecen en la app como *"Pendiente: el Integrante N debe completar…"*.

### Prioridad de carga en la app

| Recurso | 1.ª opción | Si no existe |
|---|---|---|
| Datos | `data/train.csv` → `data/dataset.csv` | Datos sintéticos de demostración |
| Modelo | `models/pipeline_final.joblib` | Regresión logística provisional (marcada en la app) |
| Métricas | `models/metricas.json` | Métricas calculadas del modelo provisional |

---

## Ejecutar localmente

Requisitos: Python 3.11 o superior y Git.

```bash
# 1. Clonar
git clone https://github.com/Daii1808/solemne3-crisp-dm.git
cd solemne3-crisp-dm

# 2. Crear y activar un entorno virtual
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la app (siempre desde la raíz del repositorio)
streamlit run app/app.py
```

La app se abre en http://localhost:8501. Para los cuadernos, instalar además `pip install jupyter` y abrirlos desde la carpeta `notebooks/`.

## Publicar en Streamlit Community Cloud

1. Entrar a [share.streamlit.io](https://share.streamlit.io/) con la cuenta de GitHub → **Create app** → **Deploy a public app from GitHub**.
2. **Repository:** `Daii1808/solemne3-crisp-dm` · **Branch:** `main` · **Main file path:** `app/app.py`.
3. Abrir la URL `.streamlit.app` en una ventana de incógnito para confirmar que carga **sin pedir login**.
4. Pegar la URL al inicio de este README y en la portada del informe.

> Si la URL no abre o pide credenciales al evaluar, los criterios 9.2, 9.3, 9.4 y 9.6 reciben 0 puntos. Mantener la app activa hasta la publicación de notas.

---

## Qué muestra el dashboard

| Pestaña | Contenido | Criterio |
|---|---|---|
| **Resumen** | Contexto, usuario, decisión, fuente UCI, hallazgo principal e indicadores | 9.6 |
| **Exploración** | Filtro por segmento y rango numérico (barra lateral) que actualizan KPIs y gráficos | 9.6 |
| **Modelo** | Métricas en prueba, criterio de éxito, matriz de confusión, importancia de variables, limitaciones y análisis de umbral | 9.2 |
| **Nuevo registro** | Formulario y carga de CSV que pasan por el pipeline y devuelven clase y probabilidad | 9.3 |
| *(transversal)* | Validación de vacíos, tipos, rangos, categorías y columnas faltantes con mensajes de corrección | 9.4 |
