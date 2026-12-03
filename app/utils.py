"""
Utilidades del dashboard — Solemne III (CRISP-DM).

Responsable: Integrante 4.

Este módulo NO importa Streamlit, por lo que también se puede usar desde los
cuadernos (por ejemplo, para leer la semilla común):

    import sys; sys.path.append("..")
    from app.utils import SEMILLA

Contiene:
    * Configuración global (número de grupo / semilla y rutas del repositorio).
    * Carga de artefactos reales (data/train.csv, models/pipeline_final.joblib,
      models/metricas.json) con respaldo automático a datos y modelo de
      demostración cuando todavía no existen.
    * Validación de registros nuevos (formulario o CSV).
    * Predicción y análisis de umbral.
"""

from __future__ import annotations

import copy
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import sys as _sys

_sys.modules.setdefault("utils", _sys.modules[__name__])

# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN GLOBAL — ÚNICO LUGAR DONDE SE EDITA LA SEMILLA
# ---------------------------------------------------------------------------

#: Semilla común del proyecto (Grupo 1). Todo el proyecto (cuadernos y app)
#: usa SEMILLA como random_state.
NUMERO_DE_GRUPO: int = 1
SEMILLA: int = NUMERO_DE_GRUPO

#: Nombre de la columna objetivo. Si se deja en None se toma de
#: models/metricas.json ("proyecto" -> "variable_objetivo") o se detecta sola.
VARIABLE_OBJETIVO: str | None = None

# Rutas resueltas desde la raíz del repo: funcionan igual en local
# (streamlit run app/app.py) y en Streamlit Community Cloud.
RAIZ = Path(__file__).resolve().parent.parent
DIR_DATA = RAIZ / "data"
DIR_MODELS = RAIZ / "models"
RUTA_DATASET = DIR_DATA / "dataset.csv"
RUTA_TRAIN = DIR_DATA / "train.csv"
RUTA_TEST = DIR_DATA / "test.csv"
RUTA_PIPELINE = DIR_MODELS / "pipeline_final.joblib"
RUTA_METRICAS = DIR_MODELS / "metricas.json"

# Límites de seguridad para entradas del usuario y modelos provisionales.
MAX_FILAS_CSV = 1_000
MAX_CATEGORIAS_SELECTOR = 60
MAX_FILAS_MODELO_PROVISIONAL = 20_000
MAX_CLASES_PROVISIONAL = 20

NOMBRES_OBJETIVO_COMUNES = (
    "y", "target", "objetivo", "class", "clase", "label",
    "default payment next month", "default.payment.next.month",
    "revenue", "machine failure", "readmitted",
)
ETIQUETAS_POSITIVAS = {"yes", "sí", "si", "1", "1.0", "true", "verdadero"}

TECNICAS_VALIDAS = {"clasificacion", "agrupamiento", "asociacion"}


# ---------------------------------------------------------------------------
# 2. EXCEPCIONES CON MENSAJES PARA EL USUARIO
# ---------------------------------------------------------------------------

class ErrorValidacion(Exception):
    """Uno o más datos ingresados no cumplen el esquema esperado."""

    def __init__(self, errores: list[str]):
        self.errores = errores
        super().__init__("; ".join(errores))


class ErrorPrediccion(Exception):
    """El modelo no pudo procesar un registro que sí pasó la validación."""


# ---------------------------------------------------------------------------
# 3. CONTRATO DE models/metricas.json (VALORES POR DEFECTO)
# ---------------------------------------------------------------------------

def _pendiente(clave: str, responsable: str) -> str:
    return f"Pendiente: el {responsable} debe completar «{clave}» en models/metricas.json."


#: Plantilla usada cuando ya hay datos reales pero falta información en
#: models/metricas.json. Cada texto indica quién debe completarlo.
PROYECTO_PENDIENTE: dict[str, Any] = {
    "titulo": "Panel de Análisis y Predicción",
    "pregunta": _pendiente("proyecto.pregunta", "Integrante 1"),
    "contexto": _pendiente("proyecto.contexto", "Integrante 1"),
    "usuario": _pendiente("proyecto.usuario", "Integrante 1"),
    "decision": _pendiente("proyecto.decision", "Integrante 1"),
    "fuente_nombre": _pendiente("proyecto.fuente_nombre", "Integrante 1"),
    "fuente_url": "https://archive.ics.uci.edu/",
    "datos_sinteticos": "No informado",
    "variable_objetivo": None,
    "clase_positiva": None,
    "tecnica": "clasificacion",
    "unidades": {},
    "columnas_categoricas": [],
}

METRICAS_PENDIENTES: dict[str, Any] = {
    "modelo": {
        "nombre": _pendiente("modelo.nombre", "Integrante 3"),
        "linea_base": "",
        "cuaderno_celda": "",
        "umbral_decision": 0.5,
    },
    "metricas_test": {},
    "criterio_exito": {
        "metrica": "",
        "umbral": None,
        "valor": None,
        "cumple": "",
        "detalle": "",
        "justificacion": _pendiente("criterio_exito.justificacion", "Integrante 1"),
    },
    "tramos_probabilidad": [],
    "matriz_confusion": {"etiquetas": [], "valores": []},
    "importancia_variables": {"variables": [], "valores": [], "metodo": ""},
    "clusters": {"etiquetas": [], "tamanos": [], "silueta_por_cluster": []},
    "reglas": [],
    "hallazgo": {
        "texto": _pendiente("hallazgo.texto", "Integrante 3"),
        "implicacion": _pendiente("hallazgo.implicacion", "Integrante 3"),
        "cuaderno_celda": "",
    },
    "interpretacion": "",
    "limitaciones": [],
}

PROYECTO_DEMO: dict[str, Any] = {
    "titulo": "Priorización de clientes para una campaña de depósito a plazo",
    "pregunta": "¿Qué clientes tienen mayor probabilidad de aceptar la oferta si los contactamos?",
    "contexto": (
        "Una entidad financiera dispone de un presupuesto limitado de llamadas para su "
        "próxima campaña de depósitos a plazo. Contactar a todos los clientes es caro y "
        "genera rechazo; el objetivo es ordenar la cartera según la probabilidad de aceptación."
    ),
    "usuario": "Jefatura de campañas comerciales",
    "decision": "A qué clientes llamar primero y dónde cortar la lista de contactos.",
    "fuente_nombre": "Datos sintéticos de demostración (se reemplazan por el dataset UCI elegido)",
    "fuente_url": "https://archive.ics.uci.edu/",
    "datos_sinteticos": "Sí — generados por app/utils.py solo para probar el despliegue",
    "variable_objetivo": "acepta_oferta",
    "clase_positiva": "Sí",
    "tecnica": "clasificacion",
    "unidades": {
        "edad": "años",
        "ingreso_mensual": "CLP",
        "antiguedad_meses": "meses",
        "n_productos": "productos",
        "contactos_previos": "llamadas",
    },
}


def _fusionar(base: dict, extra: dict | None) -> dict:
    """Fusión profunda: los valores de `extra` (no vacíos) reemplazan a `base`."""
    resultado = copy.deepcopy(base)
    for clave, valor in (extra or {}).items():
        if isinstance(valor, dict) and isinstance(resultado.get(clave), dict):
            resultado[clave] = _fusionar(resultado[clave], valor)
        elif valor not in (None, "", [], {}):
            resultado[clave] = valor
    return resultado


# ---------------------------------------------------------------------------
# 4. VARIABLES NUEVAS CREADAS CON IA — [INTEGRANTE 2]
# ---------------------------------------------------------------------------

def crear_variables_ia(df: pd.DataFrame) -> pd.DataFrame:
    """[INTEGRANTE 2] Crea las 3 variables conductuales derivadas con apoyo de IA
    (Cuaderno 1, celda 9), fila a fila y sin fuga de información."""
    df_new = df.copy()
    if {"ProductRelated", "ProductRelated_Duration"} <= set(df_new.columns):
        df_new["Avg_Product_Duration"] = np.where(
            df_new["ProductRelated"] > 0,
            df_new["ProductRelated_Duration"] / df_new["ProductRelated"],
            0.0,
        )
    if {"Administrative", "Informational", "ProductRelated"} <= set(df_new.columns):
        total_pages = df_new["Administrative"] + df_new["Informational"] + df_new["ProductRelated"]
        df_new["Product_Page_Ratio"] = np.where(
            total_pages > 0,
            df_new["ProductRelated"] / total_pages,
            0.0,
        )
    if {"ExitRates", "BounceRates"} <= set(df_new.columns):
        df_new["Exit_Minus_Bounce"] = df_new["ExitRates"] - df_new["BounceRates"]
    return df_new


class PreprocesadorShoppers(BaseEstimator, TransformerMixin):
    """Transforma las 17 variables crudas de Online Shoppers en las 71 columnas
    exactas de entrenamiento (One-Hot alineado a X_train + 3 variables de IA)."""

    COLS_NOMINALES = ("Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType")
    COLS_CODIGOS_INT = ("OperatingSystems", "Browser", "Region", "TrafficType")

    def __init__(self, columnas_salida: list[str] | None = None):
        self.columnas_salida = columnas_salida

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PreprocesadorShoppers":
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X_enc = self._codificar_entrenamiento(X)
        X_fe = crear_variables_ia(X_enc)
        self.columnas_salida_ = list(self.columnas_salida) if self.columnas_salida else list(X_fe.columns)
        return self

    def _normalizar_tipos(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "Weekend" in df.columns:
            df["Weekend"] = df["Weekend"].map(
                lambda v: 1 if str(v).strip().lower() in {"true", "1", "1.0", "sí", "si", "verdadero"} else 0
            ).astype(int)
        for col in self.COLS_CODIGOS_INT:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col]).astype(int)
        for col in df.columns:
            if col not in self.COLS_NOMINALES and col != "Weekend":
                df[col] = pd.to_numeric(df[col])
        return df

    def _codificar_entrenamiento(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._normalizar_tipos(X)
        presentes = [c for c in self.COLS_NOMINALES if c in df.columns]
        return pd.get_dummies(df, columns=presentes, drop_first=True, dtype=int)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._normalizar_tipos(X)
        presentes = [c for c in self.COLS_NOMINALES if c in df.columns]
        # Sin drop_first para que registros individuales conserven su categoría activa;
        # reindex descarta la categoría base de referencia y rellena ausentes con 0.
        X_enc = pd.get_dummies(df, columns=presentes, drop_first=False, dtype=int)
        X_fe = crear_variables_ia(X_enc)
        return X_fe.reindex(columns=self.columnas_salida_, fill_value=0)


# ---------------------------------------------------------------------------
# 5. DATOS Y MODELO DE DEMOSTRACIÓN
# ---------------------------------------------------------------------------

def generar_datos_demo(n: int = 2_000, semilla: int = SEMILLA) -> pd.DataFrame:
    """Genera una cartera sintética de clientes con una relación realista
    entre variables y aceptación de la oferta. Solo para probar la app."""
    rng = np.random.default_rng(semilla)
    segmento = rng.choice(["Personas", "Pyme", "Premium"], n, p=[0.62, 0.25, 0.13])
    canal = rng.choice(["Sucursal", "Web", "App", "Teléfono"], n, p=[0.30, 0.25, 0.30, 0.15])
    base_ingreso = np.select(
        [segmento == "Personas", segmento == "Pyme"], [850_000, 1_600_000], 3_200_000
    )
    ingreso = np.round(rng.lognormal(np.log(base_ingreso), 0.35), -3)
    edad = rng.integers(18, 76, n)
    antiguedad = rng.integers(0, 241, n)
    n_productos = np.clip(rng.poisson(1.2, n) + 1, 1, 7)
    contactos = np.clip(rng.poisson(2.0, n), 0, 15)

    logit = (
        -3.2
        + 1.5 * (segmento == "Premium") + 0.6 * (segmento == "Pyme")
        + 1.1 * (canal == "App") + 0.5 * (canal == "Web") - 0.6 * (canal == "Teléfono")
        + 0.011 * antiguedad
        + 0.55 * (n_productos - 2)
        - 0.45 * (contactos - 2)
        + 0.70 * (np.log(ingreso) - np.log(1_000_000))
        - 0.025 * np.abs(edad - 42)
    )
    probabilidad = 1 / (1 + np.exp(-logit))
    acepta = np.where(rng.random(n) < probabilidad, "Sí", "No")

    return pd.DataFrame({
        "edad": edad,
        "ingreso_mensual": ingreso.astype(int),
        "antiguedad_meses": antiguedad,
        "n_productos": n_productos,
        "contactos_previos": contactos,
        "segmento": segmento,
        "canal": canal,
        "acepta_oferta": acepta,
    })


def construir_pipeline_referencia(X: pd.DataFrame, semilla: int = SEMILLA) -> Pipeline:
    """Pipeline genérico (imputación + escalado + one-hot + regresión logística).

    Se usa como modelo de demostración o provisional; NO reemplaza al modelo
    ganador que debe exportar el Integrante 2.
    """
    numericas = X.select_dtypes(include="number").columns.tolist()
    categoricas = [c for c in X.columns if c not in numericas]
    preprocesamiento = ColumnTransformer([
        ("num", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), numericas),
        ("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20)),
        ]), categoricas),
    ])
    return Pipeline([
        ("preprocesamiento", preprocesamiento),
        ("modelo", LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=semilla)),
    ])


# ---------------------------------------------------------------------------
# 6. LECTURA DE ARCHIVOS
# ---------------------------------------------------------------------------

def _detectar_separador(muestra: str) -> str:
    primera_linea = muestra.splitlines()[0] if muestra else ""
    return ";" if primera_linea.count(";") > primera_linea.count(",") else ","


def leer_csv_local(ruta: Path) -> pd.DataFrame:
    """Lee un CSV del repositorio detectando ',' o ';' (p. ej. Bank Marketing)."""
    with open(ruta, encoding="utf-8", errors="replace") as f:
        separador = _detectar_separador(f.read(4_096))
    return pd.read_csv(ruta, sep=separador)


def firma_archivos() -> tuple:
    """Fecha de modificación de cada artefacto. La app la usa como llave de
    caché: si un compañero sube un archivo nuevo, se recarga solo."""
    rutas = (RUTA_DATASET, RUTA_TRAIN, RUTA_TEST, RUTA_PIPELINE, RUTA_METRICAS)
    return tuple((r.name, r.stat().st_mtime if r.exists() else None) for r in rutas)


def detectar_objetivo(df: pd.DataFrame, preferida: str | None = None) -> str | None:
    """Columna objetivo: la indicada, un nombre típico de los datasets UCI
    permitidos o, como último recurso, la última columna si es categórica."""
    if preferida and preferida in df.columns:
        return preferida
    por_minusculas = {c.lower().strip(): c for c in df.columns}
    for nombre in NOMBRES_OBJETIVO_COMUNES:
        if nombre in por_minusculas:
            return por_minusculas[nombre]
    ultima = df.columns[-1]
    if df[ultima].nunique(dropna=True) <= 10:
        return ultima
    return None


def detectar_clase_positiva(clases: list, preferida: Any = None) -> Any:
    """Devuelve la clase positiva respetando su tipo original (str, int o bool)."""
    if not clases:
        return None
    if preferida is not None:
        for c in clases:
            if str(c) == str(preferida):
                return c
    for c in clases:
        if str(c).strip().lower() in ETIQUETAS_POSITIVAS:
            return c
    return clases[-1]


def _es_clasificable(y: pd.Series) -> bool:
    return 2 <= y.nunique(dropna=True) <= MAX_CLASES_PROVISIONAL


# ---------------------------------------------------------------------------
# 7. EVALUACIÓN
# ---------------------------------------------------------------------------

def _indice_positivo(pipeline, clase_positiva) -> int | None:
    clases = list(getattr(pipeline, "classes_", []))
    for i, c in enumerate(clases):
        if str(c) == str(clase_positiva):
            return i
    return None


def es_binario_con_probabilidad(pipeline, clase_positiva) -> bool:
    return (
        pipeline is not None
        and hasattr(pipeline, "predict_proba")
        and len(getattr(pipeline, "classes_", [])) == 2
        and _indice_positivo(pipeline, clase_positiva) is not None
    )


def evaluar_clasificacion(pipeline, X: pd.DataFrame, y: pd.Series, clase_positiva,
                          umbral: float = 0.5) -> dict:
    """Métricas y matriz de confusión. En problemas binarios aplica `umbral`
    sobre la probabilidad de la clase positiva."""
    if es_binario_con_probabilidad(pipeline, clase_positiva):
        idx = _indice_positivo(pipeline, clase_positiva)
        clases = list(pipeline.classes_)
        negativa = clases[1 - idx]
        prob = pipeline.predict_proba(X)[:, idx]
        real = (y.astype(str) == str(clase_positiva)).astype(int)
        pred = (prob >= umbral).astype(int)
        matriz = confusion_matrix(real, pred, labels=[0, 1])
        metricas = {
            "accuracy": accuracy_score(real, pred),
            "precision": precision_score(real, pred, zero_division=0),
            "recall": recall_score(real, pred, zero_division=0),
            "f1": f1_score(real, pred, zero_division=0),
            "roc_auc": roc_auc_score(real, prob) if real.nunique() == 2 else float("nan"),
        }
        etiquetas = [str(negativa), str(clase_positiva)]
    else:
        pred = pipeline.predict(X)
        etiquetas_raw = sorted(pd.unique(np.concatenate([y.to_numpy(), pred])), key=str)
        matriz = confusion_matrix(y, pred, labels=etiquetas_raw)
        metricas = {
            "accuracy": accuracy_score(y, pred),
            "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        }
        etiquetas = [str(e) for e in etiquetas_raw]
    return {
        "metricas": {k: round(float(v), 4) for k, v in metricas.items()},
        "matriz_confusion": {"etiquetas": etiquetas, "valores": matriz.astype(int).tolist()},
    }


def curva_umbral(pipeline, X: pd.DataFrame, y: pd.Series, clase_positiva) -> pd.DataFrame:
    """Precisión, recall y F1 para umbrales de 0,05 a 0,95 (análisis de sensibilidad)."""
    idx = _indice_positivo(pipeline, clase_positiva)
    prob = pipeline.predict_proba(X)[:, idx]
    real = (y.astype(str) == str(clase_positiva)).astype(int)
    filas = []
    for u in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred = (prob >= u).astype(int)
        filas.append({
            "umbral": u,
            "Precisión": precision_score(real, pred, zero_division=0),
            "Recall": recall_score(real, pred, zero_division=0),
            "F1": f1_score(real, pred, zero_division=0),
            "% contactados": pred.mean(),
        })
    return pd.DataFrame(filas)


def _importancia_permutacion(pipeline, X, y, semilla) -> dict:
    resultado = permutation_importance(
        pipeline, X, y, n_repeats=5, random_state=semilla, scoring="balanced_accuracy"
    )
    orden = np.argsort(resultado.importances_mean)[::-1]
    return {
        "variables": [str(X.columns[i]) for i in orden],
        "valores": [round(float(resultado.importances_mean[i]), 4) for i in orden],
        "metodo": "Importancia por permutación (caída de exactitud balanceada en prueba)",
    }


def _metricas_calculadas(pipeline, X_test, y_test, clase_positiva, semilla, nombre) -> dict:
    evaluacion = evaluar_clasificacion(pipeline, X_test, y_test, clase_positiva)
    return {
        "modelo": {"nombre": nombre, "umbral_decision": 0.5},
        "metricas_test": evaluacion["metricas"],
        "matriz_confusion": evaluacion["matriz_confusion"],
        "importancia_variables": _importancia_permutacion(pipeline, X_test, y_test, semilla),
        "n_test": int(len(X_test)),
    }


# ---------------------------------------------------------------------------
# 8. ESQUEMA DE ENTRADA Y VALIDACIÓN
# ---------------------------------------------------------------------------

@dataclass
class Campo:
    """Describe una variable de entrada del modelo y sus valores permitidos."""
    nombre: str
    tipo: str  # "numerico" | "entero" | "categorico" | "booleano" | "texto"
    permite_vacio: bool = False
    minimo: float | None = None
    maximo: float | None = None
    sugerido: Any = None
    categorias: list = field(default_factory=list)


def construir_esquema(df: pd.DataFrame, columnas: list[str],
                      categoricas_forzadas: list[str] | None = None) -> list[Campo]:
    forzadas = set(categoricas_forzadas or [])
    esquema: list[Campo] = []
    for col in columnas:
        if col not in df.columns:
            esquema.append(Campo(col, "texto", permite_vacio=False, sugerido=""))
            continue
        serie = df[col]
        permite_vacio = False
        if pd.api.types.is_bool_dtype(serie):
            esquema.append(Campo(col, "booleano", permite_vacio, categorias=[True, False],
                                 sugerido=bool(serie.mode().iloc[0])))
        elif col in forzadas:
            valores_unicos = serie.dropna().unique()
            if pd.api.types.is_numeric_dtype(serie) and bool(np.all(np.mod(valores_unicos, 1) == 0)):
                categorias = [str(int(v)) for v in sorted(valores_unicos)]
                modo = str(int(serie.mode().iloc[0])) if len(categorias) else None
            else:
                categorias = sorted(serie.dropna().astype(str).unique().tolist())
                modo = str(serie.mode().iloc[0]) if len(categorias) else None
            esquema.append(Campo(col, "categorico", permite_vacio, categorias=categorias, sugerido=modo))
        elif pd.api.types.is_numeric_dtype(serie):
            valores = serie.dropna()
            entero = bool(len(valores)) and bool(np.all(np.mod(valores, 1) == 0))
            esquema.append(Campo(
                col, "entero" if entero else "numerico", permite_vacio,
                minimo=float(valores.min()) if len(valores) else None,
                maximo=float(valores.max()) if len(valores) else None,
                sugerido=float(valores.median()) if len(valores) else None,
            ))
        else:
            categorias = sorted(serie.dropna().astype(str).unique().tolist())
            if len(categorias) <= MAX_CATEGORIAS_SELECTOR:
                esquema.append(Campo(col, "categorico", permite_vacio, categorias=categorias,
                                     sugerido=str(serie.mode().iloc[0]) if len(categorias) else None))
            else:
                esquema.append(Campo(col, "texto", permite_vacio,
                                     sugerido=str(serie.mode().iloc[0]) if len(categorias) else ""))
    return esquema


def _formatear_numero(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".") if float(x).is_integer() else f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def describir_rango(campo: Campo) -> str:
    if campo.tipo in ("numerico", "entero") and campo.minimo is not None:
        return f"{_formatear_numero(campo.minimo)} a {_formatear_numero(campo.maximo)}"
    if campo.tipo in ("categorico", "booleano"):
        return ", ".join(map(str, campo.categorias[:8])) + ("…" if len(campo.categorias) > 8 else "")
    return "texto libre"


def _es_vacio(valor: Any) -> bool:
    if valor is None:
        return True
    if isinstance(valor, float) and np.isnan(valor):
        return True
    return isinstance(valor, str) and valor.strip() == ""


def _validar_valor(campo: Campo, valor: Any) -> tuple[Any, str | None]:
    """Convierte `valor` al tipo del campo o devuelve un mensaje de corrección."""
    if _es_vacio(valor):
        if campo.permite_vacio:
            return np.nan, None
        return None, "está vacío. Ingresa un valor; este campo es obligatorio."

    if campo.tipo in ("numerico", "entero"):
        texto = str(valor).strip().replace(" ", "")
        if isinstance(valor, str) and "," in texto:
            # Admite coma decimal ("3,5") y puntos de miles ("1.200.000").
            texto = texto.replace(".", "").replace(",", ".")
        elif isinstance(valor, str) and texto.count(".") > 1:
            texto = texto.replace(".", "")
        try:
            numero = float(texto)
        except ValueError:
            tipo_txt = "un número entero" if campo.tipo == "entero" else "un valor numérico"
            return None, f"«{valor}» no es un número. Escribe {tipo_txt} (ej. {_formatear_numero(campo.sugerido or 0)})."
        if not np.isfinite(numero):
            return None, "no es un número finito."
        if campo.tipo == "entero" and not float(numero).is_integer():
            return None, f"debe ser un número entero (recibido {valor})."
        if campo.minimo is not None and not (campo.minimo <= numero <= campo.maximo):
            return None, (f"{_formatear_numero(numero)} está fuera del rango permitido "
                          f"({describir_rango(campo)}, observado en entrenamiento).")
        return (int(numero) if campo.tipo == "entero" else numero), None

    if campo.tipo == "booleano":
        texto = str(valor).strip().lower()
        if texto in {"true", "1", "sí", "si", "verdadero"}:
            return True, None
        if texto in {"false", "0", "no", "falso"}:
            return False, None
        return None, f"«{valor}» no es válido. Usa True o False."

    if campo.tipo == "categorico":
        texto = str(valor).strip()
        if texto not in campo.categorias and texto.endswith(".0") and texto[:-2] in campo.categorias:
            texto = texto[:-2]
        if texto not in campo.categorias:
            return None, f"«{texto}» no es una categoría conocida. Opciones: {describir_rango(campo)}."
        return texto, None

    return str(valor).strip(), None


def validar_registros(df: pd.DataFrame, esquema: list[Campo], max_errores: int = 15) -> pd.DataFrame:
    """Valida y tipa cada fila. Lanza ErrorValidacion con mensajes accionables."""
    errores: list[str] = []
    if df.empty:
        raise ErrorValidacion(["No hay registros para evaluar. Ingresa al menos una fila."])
    faltantes = [c.nombre for c in esquema if c.nombre not in df.columns]
    if faltantes:
        raise ErrorValidacion([
            f"Faltan columnas: {', '.join(faltantes)}. Descarga la plantilla CSV y respeta "
            "los encabezados exactamente (mayúsculas, tildes y espacios)."
        ])
    limpio = {c.nombre: [] for c in esquema}
    for i, (_, fila) in enumerate(df.iterrows(), start=1):
        for campo in esquema:
            valor, error = _validar_valor(campo, fila[campo.nombre])
            if error:
                prefijo = f"Fila {i}, " if len(df) > 1 else ""
                errores.append(f"{prefijo}«{campo.nombre}» {error}")
            limpio[campo.nombre].append(valor)
    if errores:
        extra = len(errores) - max_errores
        lista = errores[:max_errores] + ([f"… y {extra} errores más."] if extra > 0 else [])
        raise ErrorValidacion(lista)
    resultado = pd.DataFrame(limpio)
    for campo in esquema:
        if campo.tipo in ("numerico", "entero"):
            resultado[campo.nombre] = pd.to_numeric(resultado[campo.nombre])
    return resultado


def leer_csv_subido(contenido: bytes) -> pd.DataFrame:
    """Lee un CSV subido por el usuario con mensajes claros ante cualquier falla."""
    if not contenido:
        raise ErrorValidacion(["El archivo está vacío. Sube un CSV con encabezados y al menos una fila."])
    texto = None
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            texto = contenido.decode(codificacion)
            break
        except UnicodeDecodeError:
            continue
    if texto is None:
        raise ErrorValidacion(["No se pudo leer el archivo. Guárdalo como CSV (UTF-8)."])
    try:
        df = pd.read_csv(io.StringIO(texto), sep=_detectar_separador(texto), dtype=str,
                         keep_default_na=False)
    except Exception as exc:  # pandas lanza varios tipos según el error de formato
        raise ErrorValidacion([f"El archivo no tiene formato CSV válido ({exc.__class__.__name__}). "
                               "Revisa que use comas o punto y coma como separador."]) from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ErrorValidacion(["El CSV solo tiene encabezados. Agrega al menos una fila de datos."])
    if len(df) > MAX_FILAS_CSV:
        raise ErrorValidacion([f"El CSV tiene {len(df):,} filas; el máximo es {MAX_FILAS_CSV:,}. Divide el archivo."])
    return df


def plantilla_csv(esquema: list[Campo]) -> bytes:
    fila = {}
    for c in esquema:
        if c.tipo == "entero" and c.sugerido is not None:
            fila[c.nombre] = int(round(c.sugerido))
        else:
            fila[c.nombre] = c.sugerido
    return pd.DataFrame([fila]).to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# 9. PREDICCIÓN
# ---------------------------------------------------------------------------

def predecir(pipeline, X: pd.DataFrame, clase_positiva=None, umbral: float = 0.5,
             tecnica: str = "clasificacion") -> pd.DataFrame:
    """Aplica el pipeline completo (mismo preprocesamiento del entrenamiento)."""
    if pipeline is None:
        raise ErrorPrediccion("El modelo todavía no está disponible en models/pipeline_final.joblib.")
    try:
        if tecnica == "clasificacion" and es_binario_con_probabilidad(pipeline, clase_positiva):
            idx = _indice_positivo(pipeline, clase_positiva)
            negativa = list(pipeline.classes_)[1 - idx]
            prob = pipeline.predict_proba(X)[:, idx]
            return pd.DataFrame({
                "prediccion": np.where(prob >= umbral, str(clase_positiva), str(negativa)),
                "probabilidad_positiva": prob.round(4),
            })
        if tecnica == "clasificacion" and hasattr(pipeline, "predict_proba"):
            prob = pipeline.predict_proba(X)
            clases = np.array(list(pipeline.classes_)).astype(str)
            return pd.DataFrame({"prediccion": clases[prob.argmax(axis=1)],
                                 "probabilidad": prob.max(axis=1).round(4)})
        etiqueta = "cluster" if tecnica == "agrupamiento" else "prediccion"
        return pd.DataFrame({etiqueta: pipeline.predict(X)})
    except Exception as exc:
        raise ErrorPrediccion(
            "El modelo no pudo procesar el registro "
            f"({exc.__class__.__name__}: {str(exc)[:160]}). Verifica que las columnas "
            "coincidan con las usadas al entrenar el pipeline."
        ) from exc


def reglas_coincidentes(reglas: list[dict], items: list[str]) -> pd.DataFrame:
    """Reglas de asociación cuyo antecedente está contenido en `items`."""
    conjunto = set(items)
    filas = [r for r in reglas if set(r.get("antecedentes", [])) <= conjunto]
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    for col in ("antecedentes", "consecuentes"):
        if col in df:
            df[col] = df[col].apply(lambda v: ", ".join(v) if isinstance(v, list) else v)
    return df.sort_values("lift", ascending=False) if "lift" in df else df


# ---------------------------------------------------------------------------
# 10. CARGA CENTRAL DE ARTEFACTOS (real -> provisional -> demo)
# ---------------------------------------------------------------------------

@dataclass
class Artefactos:
    datos: pd.DataFrame
    test: pd.DataFrame | None
    pipeline: Any
    metricas: dict
    proyecto: dict
    objetivo: str | None
    clase_positiva: Any
    tecnica: str
    esquema: list[Campo]
    origen: dict
    avisos: list[str] = field(default_factory=list)


def _cargar_metricas_json(avisos: list[str]) -> dict | None:
    if not RUTA_METRICAS.exists():
        return None
    try:
        with open(RUTA_METRICAS, encoding="utf-8") as f:
            contenido = json.load(f)
        if not isinstance(contenido, dict):
            raise ValueError("el archivo debe contener un objeto JSON {...}")
        return contenido
    except Exception as exc:
        avisos.append(f"models/metricas.json no es un JSON válido ({exc}). Se ignoró.")
        return None


def _modo_demo(avisos: list[str]) -> Artefactos:
    datos = generar_datos_demo()
    objetivo = PROYECTO_DEMO["variable_objetivo"]
    train, test = train_test_split(datos, test_size=0.2, stratify=datos[objetivo], random_state=SEMILLA)
    X_train, y_train = train.drop(columns=objetivo), train[objetivo]
    pipeline = construir_pipeline_referencia(X_train).fit(X_train, y_train)
    clase_pos = detectar_clase_positiva(list(pipeline.classes_), PROYECTO_DEMO["clase_positiva"])

    calculadas = _metricas_calculadas(
        pipeline, test.drop(columns=objetivo), test[objetivo], clase_pos, SEMILLA,
        "Regresión logística balanceada (demostración)",
    )
    recall = calculadas["metricas_test"]["recall"]
    principal = calculadas["importancia_variables"]["variables"][0]
    tasa_pos = (datos[objetivo] == clase_pos).mean()
    metricas = _fusionar(METRICAS_PENDIENTES, calculadas)
    metricas.update({
        "criterio_exito": {
            "metrica": "recall",
            "umbral": 0.70,
            "valor": recall,
            "cumple": "Sí" if recall >= 0.70 else ("Parcialmente" if recall >= 0.60 else "No"),
            "justificacion": (
                "Perder a un cliente interesado cuesta más que una llamada adicional, "
                "por eso se prioriza detectar al menos 7 de cada 10 aceptaciones."
            ),
        },
        "hallazgo": {
            "texto": (f"«{principal}» es la variable que más mueve la predicción: al desordenarla, "
                      "el modelo pierde más capacidad de distinguir quién acepta."),
            "implicacion": (f"Solo el {tasa_pos:.0%} de la cartera acepta. Ordenar la lista por "
                            "probabilidad permite concentrar las llamadas en el tramo alto en vez de "
                            "contactar a todos por igual."),
            "cuaderno_celda": "Demostración — sin cuaderno asociado",
        },
        "interpretacion": (
            "La matriz muestra cuántos clientes del conjunto de prueba fueron clasificados "
            "correctamente. Con clases desbalanceadas, el recall de la clase «Sí» es más "
            "informativo que la exactitud global."
        ),
        "limitaciones": [
            "Datos sintéticos: los resultados no describen clientes reales.",
            "Modelo lineal: no captura interacciones complejas entre variables.",
            "El umbral de 0,50 no considera el costo real de cada llamada.",
        ],
    })
    return Artefactos(
        datos=train.reset_index(drop=True), test=test.reset_index(drop=True), pipeline=pipeline,
        metricas=metricas, proyecto=copy.deepcopy(PROYECTO_DEMO), objetivo=objetivo,
        clase_positiva=clase_pos, tecnica="clasificacion",
        esquema=construir_esquema(train, X_train.columns.tolist()),
        origen={"datos": "demo", "pipeline": "demo", "metricas": "demo"}, avisos=avisos,
    )


def cargar_artefactos() -> Artefactos:
    """Carga todo lo necesario para la app priorizando archivos reales.

    Orden de prioridad:
        datos    -> data/train.csv  > data/dataset.csv > datos de demostración
        modelo   -> models/pipeline_final.joblib > modelo provisional > demostración
        métricas -> models/metricas.json > métricas provisionales > demostración
    """
    avisos: list[str] = []
    crudo = _cargar_metricas_json(avisos)

    datos = None
    for ruta in (RUTA_TRAIN, RUTA_DATASET):
        if ruta.exists():
            try:
                datos = leer_csv_local(ruta)
                break
            except Exception as exc:
                avisos.append(f"No se pudo leer data/{ruta.name} ({exc}).")
    if datos is None or datos.empty:
        if RUTA_PIPELINE.exists():
            avisos.append("Existe models/pipeline_final.joblib pero falta data/train.csv: "
                          "se muestra la demostración hasta que se suban los datos.")
        return _modo_demo(avisos)

    test = None
    if RUTA_TEST.exists():
        try:
            test = leer_csv_local(RUTA_TEST)
        except Exception as exc:
            avisos.append(f"No se pudo leer data/test.csv ({exc}).")

    proyecto = _fusionar(PROYECTO_PENDIENTE, (crudo or {}).get("proyecto"))
    tecnica = str(proyecto.get("tecnica", "clasificacion")).lower()
    if tecnica not in TECNICAS_VALIDAS:
        avisos.append(f"Técnica «{tecnica}» no reconocida; se asume clasificación.")
        tecnica = "clasificacion"
    objetivo = detectar_objetivo(datos, proyecto.get("variable_objetivo") or VARIABLE_OBJETIVO)
    if tecnica != "clasificacion" and objetivo and proyecto.get("variable_objetivo") is None:
        objetivo = None  # en agrupamiento/asociación no hay objetivo salvo que se declare

    pipeline, origen_pipeline = None, "ausente"
    if RUTA_PIPELINE.exists():
        try:
            pipeline, origen_pipeline = joblib.load(RUTA_PIPELINE), "real"
        except Exception as exc:
            avisos.append(
                f"No se pudo cargar models/pipeline_final.joblib ({exc.__class__.__name__}). "
                "Suele ocurrir si se exportó con otra versión de scikit-learn que la de requirements.txt."
            )

    metricas_provisionales = None
    if (pipeline is None and tecnica == "clasificacion" and objetivo
            and _es_clasificable(datos[objetivo])):
        base = datos.dropna(subset=[objetivo])
        if len(base) > MAX_FILAS_MODELO_PROVISIONAL:
            base = base.sample(MAX_FILAS_MODELO_PROVISIONAL, random_state=SEMILLA)
        if test is not None and objetivo in test.columns:
            entrenar, evaluar = base, test.dropna(subset=[objetivo])
        else:
            entrenar, evaluar = train_test_split(base, test_size=0.2, stratify=base[objetivo],
                                                 random_state=SEMILLA)
        try:
            X_e = entrenar.drop(columns=objetivo)
            pipeline = construir_pipeline_referencia(X_e).fit(X_e, entrenar[objetivo])
            origen_pipeline = "provisional"
            clase_tmp = detectar_clase_positiva(list(pipeline.classes_), proyecto.get("clase_positiva"))
            metricas_provisionales = _metricas_calculadas(
                pipeline, evaluar.drop(columns=objetivo), evaluar[objetivo], clase_tmp, SEMILLA,
                "Regresión logística de referencia (provisional)",
            )
        except Exception as exc:
            pipeline, origen_pipeline = None, "ausente"
            avisos.append(f"No se pudo entrenar el modelo provisional ({exc}).")

    if crudo:
        metricas, origen_metricas = _fusionar(METRICAS_PENDIENTES, crudo), "real"
    elif metricas_provisionales:
        metricas, origen_metricas = _fusionar(METRICAS_PENDIENTES, metricas_provisionales), "provisional"
    else:
        metricas, origen_metricas = copy.deepcopy(METRICAS_PENDIENTES), "ausente"

    clases = list(getattr(pipeline, "classes_", [])) or (
        sorted(datos[objetivo].dropna().unique().tolist(), key=str) if objetivo else [])
    clase_pos = detectar_clase_positiva(clases, proyecto.get("clase_positiva")) if tecnica == "clasificacion" else None

    columnas = list(getattr(pipeline, "feature_names_in_", [])) or [c for c in datos.columns if c != objetivo]
    no_encontradas = [c for c in columnas if c not in datos.columns]
    if no_encontradas:
        avisos.append("El pipeline espera columnas que no están en data/train.csv: "
                      + ", ".join(no_encontradas[:10]))

    return Artefactos(
        datos=datos, test=test, pipeline=pipeline, metricas=metricas, proyecto=proyecto,
        objetivo=objetivo, clase_positiva=clase_pos, tecnica=tecnica,
        esquema=construir_esquema(datos, columnas, proyecto.get("columnas_categoricas")),
        origen={"datos": "real", "pipeline": origen_pipeline, "metricas": origen_metricas},
        avisos=avisos,
    )
