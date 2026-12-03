"""
Dashboard interactivo — Solemne III (CRISP-DM).

Responsable: Integrante 4.
Ejecutar localmente desde la raíz del repositorio:

    streamlit run app/app.py

La app funciona desde el primer día con datos y modelo de demostración, y
carga automáticamente los archivos reales en cuanto aparecen en el repo:
data/train.csv, data/test.csv, models/pipeline_final.joblib y models/metricas.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Permite "import utils" tanto en local como en Streamlit Community Cloud.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils  # noqa: E402

ACENTO = "#C2410C"
NEUTRO = "#8A8578"
TINTA = "#1C1B19"

st.set_page_config(
    page_title="Dashboard Analítico",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .block-container {{ padding-top: 4rem; padding-bottom: 5.5rem; padding-left: 2.5rem; padding-right: 2.5rem; max-width: 1360px; }}
    h1, h2, h3 {{ letter-spacing: -0.02em; color: {TINTA}; }}
    h1 {{ font-weight: 800; font-size: clamp(1.8rem, 3.2vw, 2.55rem); line-height: 1.12; padding-top: 0; }}
    .bajada {{ font-size: 1.06rem; color: #4A4740; max-width: 66ch; margin-top: -.25rem; }}
    .etiqueta {{ font-size: .7rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
                 color: {NEUTRO}; margin-bottom: .25rem; }}
    .cifra {{ font-size: 2.6rem; font-weight: 800; line-height: 1; color: {TINTA}; }}
    .nota {{ font-size: .82rem; color: {NEUTRO}; }}
    .hallazgo {{ border-left: 3px solid {ACENTO}; padding: .2rem 0 .2rem 1rem; }}
    .estado {{ font-size: .78rem; display: flex; justify-content: space-between;
               border-bottom: 1px solid #E4E2DA; padding: .3rem 0; }}
    .estado b {{ font-weight: 600; }}
    .estado .real {{ color: #166534; }} .estado .otro {{ color: {ACENTO}; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 4px; transition: border-color .15s ease; }}
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {{ border-color: #C7C3B5; }}
    button[kind], .stDownloadButton button {{ border-radius: 3px; transition: transform .12s ease, box-shadow .12s ease; }}
    button[kind]:hover, .stDownloadButton button:hover {{ transform: translateY(-1px); }}
    button[kind]:focus-visible, .stDownloadButton button:focus-visible {{ outline: 2px solid {ACENTO}; outline-offset: 2px; }}
    .stTabs [data-baseweb="tab"] {{ font-weight: 600; transition: color .15s ease; }}
    @media (max-width: 768px) {{
        .block-container {{ padding-top: 3.5rem; padding-bottom: 3rem; padding-left: 1rem; padding-right: 1rem; }}
        .cifra {{ font-size: 2rem; }}
        .bajada {{ font-size: .98rem; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Formato
# ---------------------------------------------------------------------------

def fmt_num(x, decimales: int = 0) -> str:
    """Número con formato chileno: 1.234.567,8."""
    if x is None or pd.isna(x):
        return "—"
    texto = f"{x:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_pct(x, decimales: int = 1) -> str:
    return "—" if x is None or pd.isna(x) else fmt_num(x * 100, decimales) + " %"


def eje(col: str, unidades: dict) -> str:
    return f"{col} ({unidades[col]})" if col in unidades else col


NOMBRES_METRICAS = {
    "accuracy": "Exactitud", "precision": "Precisión", "recall": "Recall", "f1": "F1-Score",
    "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision_macro": "Precisión macro",
    "recall_macro": "Recall macro", "f1_macro": "F1 macro", "silueta": "Silueta", "silhouette": "Silueta",
}


def estilo_figura(fig: go.Figure, alto: int = 380) -> go.Figure:
    fig.update_layout(
        height=alto, margin=dict(l=10, r=10, t=66, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=TINTA, size=13),
        title=dict(font=dict(size=15), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D6D3C8")
    fig.update_yaxes(gridcolor="#ECEAE3", zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Carga (cacheada; se invalida sola cuando cambia algún archivo del repo)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Cargando datos y modelo…")
def obtener_artefactos(firma: tuple) -> utils.Artefactos:
    return utils.cargar_artefactos()


@st.cache_data(show_spinner=False)
def obtener_curva_umbral(firma: tuple) -> pd.DataFrame | None:
    a = obtener_artefactos(firma)
    if a.test is None or a.objetivo not in a.test.columns or not utils.es_binario_con_probabilidad(a.pipeline, a.clase_positiva):
        return None
    test = a.test.dropna(subset=[a.objetivo])
    return utils.curva_umbral(a.pipeline, test.drop(columns=a.objetivo), test[a.objetivo], a.clase_positiva)


firma = utils.firma_archivos()
try:
    A = obtener_artefactos(firma)
except Exception as exc:  # última barrera: la app nunca debe caerse
    st.error(f"No se pudieron cargar los artefactos del proyecto: {exc}")
    st.caption("Revisa que data/train.csv y models/metricas.json tengan el formato del README.")
    st.stop()

P, M = A.proyecto, A.metricas
UNIDADES = P.get("unidades") or {}
binario = A.tecnica == "clasificacion" and utils.es_binario_con_probabilidad(A.pipeline, A.clase_positiva)
hay_objetivo = A.objetivo is not None and A.objetivo in A.datos.columns


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

st.title(P["titulo"])
st.markdown(f'<p class="bajada">{P["pregunta"]}</p>', unsafe_allow_html=True)

if A.origen["datos"] == "demo":
    st.info(
        "**Modo demostración.** Los datos y el modelo son sintéticos y sirven para validar el "
        "despliegue. La app cambia sola a los resultados reales cuando el equipo sube "
        "`data/train.csv`, `models/pipeline_final.joblib` y `models/metricas.json`.",
        icon=":material/science:",
    )
elif A.origen["pipeline"] == "provisional":
    st.info(
        "**Modelo provisional.** Ya hay datos reales, pero falta `models/pipeline_final.joblib`. "
        "Se muestra una regresión logística de referencia que no es el modelo final.",
        icon=":material/construction:",
    )
for aviso in A.avisos:
    st.warning(aviso, icon=":material/warning:")


# ---------------------------------------------------------------------------
# Barra lateral: controles de exploración (criterio 9.6)
# ---------------------------------------------------------------------------

datos = A.datos
columnas_entrada = [c.nombre for c in A.esquema if c.nombre in datos.columns]
forzadas_cat = set(P.get("columnas_categoricas") or [])
numericas = [
    c for c in columnas_entrada
    if c not in forzadas_cat and pd.api.types.is_numeric_dtype(datos[c]) and not pd.api.types.is_bool_dtype(datos[c])
]
categoricas = [c for c in columnas_entrada if c not in numericas and 1 < datos[c].nunique() <= 40]

with st.sidebar:
    st.markdown("### Controles de exploración")
    st.caption("Filtran los gráficos e indicadores de la pestaña **Exploración**.")

    filtro_seg, valores_seg = None, []
    if categoricas:
        idx_cat = categoricas.index("VisitorType") if "VisitorType" in categoricas else 0
        filtro_seg = st.selectbox("Variable de segmentación", categoricas, index=idx_cat,
                                  help="Agrupa los registros por esta variable categórica.")
        vals_unicos = datos[filtro_seg].dropna().unique()
        if pd.api.types.is_numeric_dtype(datos[filtro_seg]) and bool((vals_unicos % 1 == 0).all()):
            opciones = [str(int(v)) for v in sorted(vals_unicos)]
        else:
            opciones = sorted(datos[filtro_seg].dropna().astype(str).unique().tolist())
        valores_seg = st.multiselect("Segmentos incluidos", opciones, default=opciones,
                                     help="Quita segmentos para comparar subgrupos.")

    var_num, rango = None, None
    if numericas:
        idx_num = numericas.index("PageValues") if "PageValues" in numericas else 0
        var_num = st.selectbox("Variable numérica", numericas, index=idx_num)
        vmin, vmax = float(datos[var_num].min()), float(datos[var_num].max())
        if vmin < vmax:
            es_entero = bool((datos[var_num].dropna() % 1 == 0).all())
            if es_entero:
                rango = st.slider(f"Rango de {eje(var_num, UNIDADES)}", int(vmin), int(vmax), (int(vmin), int(vmax)), step=1)
            else:
                rango = st.slider(f"Rango de {eje(var_num, UNIDADES)}", vmin, vmax, (vmin, vmax), step=(vmax - vmin) / 100)

    umbral_defecto = float(M.get("modelo", {}).get("umbral_decision") or 0.5)
    umbral = umbral_defecto
    if binario:
        st.markdown("### Decisión")
        umbral = st.slider(
            f"Umbral de probabilidad para «{A.clase_positiva}»", 0.05, 0.95,
            round(min(max(umbral_defecto, 0.05), 0.95), 2), 0.01,
            help="Sobre este valor, un registro se clasifica como clase positiva. "
                 "Afecta el análisis de umbral y las predicciones de nuevos registros.",
        )

    st.markdown("### Estado del repositorio")
    nombres_estado = {"real": "real", "demo": "demostración", "provisional": "provisional", "ausente": "pendiente"}
    for clave, etiqueta in (("datos", "Datos"), ("pipeline", "Modelo"), ("metricas", "Métricas")):
        valor = A.origen[clave]
        clase = "real" if valor == "real" else "otro"
        st.markdown(f'<div class="estado"><span>{etiqueta}</span><b class="{clase}">{nombres_estado[valor]}</b></div>',
                    unsafe_allow_html=True)
    nota_semilla = " · edita NUMERO_DE_GRUPO en app/utils.py" if utils.NUMERO_DE_GRUPO == 0 else ""
    st.caption(f"Semilla (random_state): {utils.SEMILLA}{nota_semilla}")


# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------

tab_resumen, tab_explorar, tab_modelo, tab_nuevo = st.tabs(
    ["Resumen", "Exploración", "Modelo", "Nuevo registro"]
)

tasa_global = None
if hay_objetivo and A.clase_positiva is not None:
    tasa_global = (datos[A.objetivo].astype(str) == str(A.clase_positiva)).mean()

# ---------------------------- Resumen --------------------------------------
with tab_resumen:
    c1, c2, c3 = st.columns([1.05, 0.95, 1.1], gap="large")
    with c1:
        st.markdown('<div class="etiqueta">Contexto del problema</div>', unsafe_allow_html=True)
        st.write(P["contexto"])
        st.markdown(f"**Usuario:** {P['usuario']}  \n**Decisión que apoya:** {P['decision']}")
    with c2:
        st.markdown('<div class="etiqueta">Fuente de datos</div>', unsafe_allow_html=True)
        st.markdown(f"[{P['fuente_nombre']}]({P['fuente_url']})")
        st.markdown(
            f"**{fmt_num(len(datos))}** registros de entrenamiento · **{len(columnas_entrada)}** variables de entrada"
            + (f"  \n**Variable objetivo:** `{A.objetivo}`" if A.objetivo else "")
        )
        st.caption(f"¿Contiene datos sintéticos? {P['datos_sinteticos']}")
    with c3:
        h = M["hallazgo"]
        st.markdown('<div class="etiqueta">Hallazgo principal</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="hallazgo"><b>{h["texto"]}</b><br><br>{h["implicacion"]}</div>',
                    unsafe_allow_html=True)
        if h.get("cuaderno_celda"):
            st.caption(f"Evidencia: {h['cuaderno_celda']}")

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Registros (entrenamiento)", fmt_num(len(datos)))
    k2.metric("Registros (prueba)", fmt_num(M.get("n_test") or (len(A.test) if A.test is not None else None)))
    k3.metric(f"Tasa de «{A.clase_positiva}»" if tasa_global is not None else "Técnica",
              fmt_pct(tasa_global) if tasa_global is not None else A.tecnica.capitalize())
    ce = M["criterio_exito"]
    if ce.get("metrica") and ce.get("umbral") is not None:
        valor_ce = ce.get("valor", M["metricas_test"].get(ce["metrica"]))
        delta_txt = ce.get("detalle_corto") or ce.get("detalle") or (None if valor_ce is None else f"obtenido {fmt_num(valor_ce, 3)}")
        k4.metric("Criterio de éxito" if ce.get("detalle")
                  else f"Criterio de éxito ({NOMBRES_METRICAS.get(ce['metrica'], ce['metrica'])} ≥ {fmt_num(ce['umbral'], 2)})",
                  ce.get("cumple") or "—", delta=delta_txt, delta_color="off", delta_arrow="off")
    else:
        k4.metric("Criterio de éxito", "Pendiente")

# ---------------------------- Exploración ----------------------------------
with tab_explorar:
    filtrado = datos
    if filtro_seg:
        filtrado = filtrado[filtrado[filtro_seg].astype(str).isin(valores_seg)]
    if var_num and rango:
        filtrado = filtrado[filtrado[var_num].between(*rango)]

    if filtrado.empty:
        st.warning("No hay registros con estos filtros. Agrega segmentos o amplía el rango en la barra lateral.",
                   icon=":material/filter_alt_off:")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Registros filtrados", fmt_num(len(filtrado)), f"{fmt_pct(len(filtrado) / len(datos))} del total",
                  delta_color="off", delta_arrow="off")
        if tasa_global is not None:
            tasa_f = (filtrado[A.objetivo].astype(str) == str(A.clase_positiva)).mean()
            diff_pp = round((tasa_f - tasa_global) * 100, 1)
            k2.metric(f"Tasa de «{A.clase_positiva}»", fmt_pct(tasa_f),
                      f"{fmt_num(diff_pp, 1)} pp vs. total",
                      delta_color="off" if diff_pp == 0 else "normal",
                      delta_arrow="off" if diff_pp == 0 else "auto")
        if var_num:
            k3.metric(f"Mediana de {var_num}", fmt_num(filtrado[var_num].median(), 1),
                      UNIDADES.get(var_num), delta_color="off", delta_arrow="off")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            if var_num:
                color = A.objetivo if hay_objetivo and datos[A.objetivo].nunique() <= 10 else None
                fig = px.histogram(
                    filtrado.assign(**({A.objetivo: filtrado[A.objetivo].astype(str)} if color else {})),
                    x=var_num, color=color, nbins=30, barmode="stack",
                    color_discrete_sequence=[NEUTRO, ACENTO, "#57534E", "#D6A77A"],
                    title=f"Distribución de {var_num}" + (f" según {A.objetivo}" if color else ""),
                    labels={var_num: eje(var_num, UNIDADES), "count": "N.º de registros"},
                )
                fig.update_yaxes(title="N.º de registros")
                st.plotly_chart(estilo_figura(fig), width="stretch")
        with g2:
            if filtro_seg:
                agrupado = filtrado.groupby(filtrado[filtro_seg].astype(str))
                if tasa_global is not None:
                    resumen = agrupado[A.objetivo].apply(lambda s: (s.astype(str) == str(A.clase_positiva)).mean())
                    resumen = resumen.sort_values(ascending=True).reset_index(name="tasa")
                    fig = px.bar(resumen, x="tasa", y=filtro_seg, orientation="h",
                                 title=f"Tasa de «{A.clase_positiva}» por {filtro_seg}",
                                 labels={"tasa": f"Tasa de «{A.clase_positiva}» (%)", filtro_seg: ""},
                                 color_discrete_sequence=[ACENTO], text=resumen["tasa"].map(fmt_pct))
                    fig.add_vline(x=tasa_global, line_dash="dot", line_color=NEUTRO,
                                  annotation_text=f"Total {fmt_pct(tasa_global)}", annotation_position="top")
                    fig.update_xaxes(tickformat=".0%")
                    st.plotly_chart(estilo_figura(fig), width="stretch")
                    mejor = resumen.iloc[-1]
                    st.caption(f"Con los filtros actuales, **{mejor[filtro_seg]}** concentra la mayor tasa "
                               f"({fmt_pct(mejor['tasa'])}), frente a {fmt_pct(tasa_global)} del total.")
                else:
                    conteo = agrupado.size().sort_values().reset_index(name="n")
                    fig = px.bar(conteo, x="n", y=filtro_seg, orientation="h", color_discrete_sequence=[ACENTO],
                                 title=f"Registros por {filtro_seg}", labels={"n": "N.º de registros", filtro_seg: ""})
                    st.plotly_chart(estilo_figura(fig), width="stretch")

        with st.expander(f"Ver registros filtrados ({fmt_num(min(len(filtrado), 500))} primeros)"):
            st.dataframe(filtrado.head(500), width="stretch", hide_index=True)

# ---------------------------- Modelo ---------------------------------------
with tab_modelo:
    mod = M["modelo"]
    st.markdown('<div class="etiqueta">Modelo elegido</div>', unsafe_allow_html=True)
    st.subheader(mod["nombre"])
    if mod.get("linea_base"):
        st.caption(f"Comparado contra la línea base: {mod['linea_base']}")
    if mod.get("cuaderno_celda"):
        st.caption(f"Métricas reportadas en {mod['cuaderno_celda']}")

    mt = M["metricas_test"]
    if mt:
        cols = st.columns(min(len(mt), 6))
        for col, (nombre, valor) in zip(cols, list(mt.items())[:6]):
            col.metric(NOMBRES_METRICAS.get(nombre, nombre), fmt_num(valor, 3) if isinstance(valor, (int, float)) else str(valor))
        detalle_n = f" (n = {fmt_num(M['n_test'])})" if M.get("n_test") else ""
        st.caption(f"Métricas calculadas sobre el conjunto de prueba reservado{detalle_n}, nunca usado en el entrenamiento.")
    else:
        st.info("Las métricas en prueba aparecerán cuando el Integrante 3 suba `models/metricas.json`.")

    ce = M["criterio_exito"]
    if ce.get("metrica"):
        with st.container(border=True):
            a, b = st.columns([1, 3])
            a.markdown('<div class="etiqueta">¿Se cumple el criterio?</div>', unsafe_allow_html=True)
            a.markdown(f'<div class="cifra">{ce.get("cumple") or "—"}</div>', unsafe_allow_html=True)
            if ce.get("detalle"):
                b.markdown(f"**{ce['detalle']}**")
            else:
                b.markdown(f"**{NOMBRES_METRICAS.get(ce['metrica'], ce['metrica'])} ≥ {fmt_num(ce.get('umbral'), 2)}** "
                           f"(obtenido: {fmt_num(ce.get('valor', mt.get(ce['metrica'])), 3)})")
            b.write(ce.get("justificacion", ""))

    g1, g2 = st.columns(2, gap="large")
    mc = M["matriz_confusion"]
    with g1:
        if mc.get("valores"):
            etiquetas = [str(e) for e in mc["etiquetas"]]
            fig = px.imshow(
                mc["valores"], x=etiquetas, y=etiquetas, text_auto=True, aspect="auto",
                color_continuous_scale=[[0, "#F5F4EF"], [1, ACENTO]],
                labels=dict(x="Clase predicha", y="Clase real", color="Registros"),
                title="Matriz de confusión en prueba (n.º de registros)",
            )
            fig.update_coloraxes(showscale=False)
            fig.update_traces(textfont_size=16)
            st.plotly_chart(estilo_figura(fig), width="stretch")
        elif A.tecnica == "agrupamiento" and M.get("clusters", {}).get("etiquetas"):
            cl = M["clusters"]
            df_cl = pd.DataFrame({"cluster": cl["etiquetas"], "tamano": cl["tamanos"]})
            fig = px.bar(df_cl, x="cluster", y="tamano", color_discrete_sequence=[ACENTO],
                         title="Tamaño por cluster (n.º de registros)",
                         labels={"cluster": "Cluster", "tamano": "N.º de registros"})
            st.plotly_chart(estilo_figura(fig), width="stretch")
        elif A.tecnica == "asociacion" and M.get("reglas"):
            reglas = pd.DataFrame(M["reglas"])
            fig = px.scatter(reglas, x="soporte", y="confianza", size="lift", color_discrete_sequence=[ACENTO],
                             title="Reglas de asociación (tamaño = lift)",
                             labels={"soporte": "Soporte (proporción)", "confianza": "Confianza (proporción)"})
            st.plotly_chart(estilo_figura(fig), width="stretch")
        else:
            st.info("El gráfico del modelo aparecerá con `matriz_confusion` en models/metricas.json.")
    with g2:
        imp = M["importancia_variables"]
        if imp.get("variables"):
            df_imp = pd.DataFrame({"variable": imp["variables"], "importancia": imp["valores"]}).head(12)
            fig = px.bar(df_imp.iloc[::-1], x="importancia", y="variable", orientation="h",
                         color_discrete_sequence=[ACENTO], title="Variables con mayor influencia",
                         labels={"importancia": "Importancia relativa", "variable": ""})
            st.plotly_chart(estilo_figura(fig), width="stretch")
            if imp.get("metodo"):
                st.caption(imp["metodo"])

    if M.get("interpretacion"):
        st.markdown(f"**Cómo leer estos resultados.** {M['interpretacion']}")
    if M.get("limitaciones"):
        st.markdown("**Limitaciones del modelo**")
        st.markdown("\n".join(f"- {l}" for l in M["limitaciones"]))

    curva = obtener_curva_umbral(firma) if binario else None
    if curva is not None:
        st.divider()
        st.markdown('<div class="etiqueta">Análisis de umbral · exploratorio</div>', unsafe_allow_html=True)
        st.subheader(f"¿Qué pasa si cambio el umbral a {fmt_num(umbral, 2)}?")
        fila = curva.iloc[(curva["umbral"] - umbral).abs().argmin()]
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Precisión", fmt_num(fila["Precisión"], 3))
        u2.metric("Recall", fmt_num(fila["Recall"], 3))
        u3.metric("F1", fmt_num(fila["F1"], 3))
        u4.metric(f"% clasificado «{A.clase_positiva}»", fmt_pct(fila["% contactados"]))
        largo = curva.melt(id_vars="umbral", value_vars=["Precisión", "Recall", "F1"], var_name="Métrica", value_name="valor")
        fig = px.line(largo, x="umbral", y="valor", color="Métrica",
                      color_discrete_map={"Precisión": NEUTRO, "Recall": ACENTO, "F1": TINTA},
                      title="Precisión, recall y F1 según el umbral (conjunto de prueba)",
                      labels={"umbral": "Umbral de probabilidad", "valor": "Valor de la métrica (0–1)"})
        fig.add_vline(x=umbral, line_dash="dot", line_color=ACENTO)
        st.plotly_chart(estilo_figura(fig, 360), width="stretch")
        st.caption("Subir el umbral reduce falsos positivos (más precisión) a cambio de perder casos positivos "
                   "(menos recall). Las métricas oficiales de arriba usan el umbral definido en el cuaderno.")

# ---------------------------- Nuevo registro --------------------------------
with tab_nuevo:
    st.markdown('<div class="etiqueta">Ingreso de nuevos registros</div>', unsafe_allow_html=True)
    st.subheader("Evaluar un caso nuevo con el modelo")
    st.caption("El registro pasa por el mismo pipeline del entrenamiento (imputación, codificación y escalado) "
               "antes de llegar al modelo.")

    def mostrar_errores(errores: list[str]) -> None:
        st.error("**Hay datos que corregir antes de predecir:**\n\n" + "\n".join(f"- {e}" for e in errores),
                 icon=":material/error:")

    def mostrar_resultado_individual(res: pd.DataFrame) -> None:
        fila = res.iloc[0]
        with st.container(border=True):
            a, b = st.columns([1, 2])
            etiqueta = "Cluster asignado" if "cluster" in res else "Clase predicha"
            valor = fila.get("cluster", fila.get("prediccion"))
            a.markdown(f'<div class="etiqueta">{etiqueta}</div><div class="cifra">{valor}</div>', unsafe_allow_html=True)
            if "probabilidad_positiva" in res:
                p = float(fila["probabilidad_positiva"])
                b.markdown(f"**Probabilidad de «{A.clase_positiva}»: {fmt_pct(p)}**")
                b.progress(min(max(p, 0.0), 1.0))
                lado = "supera" if p >= umbral else "no alcanza"
                b.caption(f"La probabilidad {lado} el umbral de decisión ({fmt_num(umbral, 2)}), "
                          f"por eso se clasifica como «{valor}». Ajusta el umbral en la barra lateral.")
                for t in M.get("tramos_probabilidad") or []:
                    if t["min"] <= p < t["max"]:
                        b.markdown(f"**Tramo comercial:** {t['tramo']} — *{t['accion']}*")
                        break
            elif "probabilidad" in res:
                b.markdown(f"**Confianza del modelo: {fmt_pct(float(fila['probabilidad']))}**")

    if A.tecnica == "asociacion":
        reglas = M.get("reglas") or []
        items = sorted({i for r in reglas for i in r.get("antecedentes", [])})
        if not reglas:
            st.info("Las reglas aparecerán cuando el Integrante 3 agregue `reglas` en models/metricas.json.")
        else:
            seleccion = st.multiselect("Productos en la canasta", items, placeholder="Elige uno o más productos")
            if seleccion:
                coincidentes = utils.reglas_coincidentes(reglas, seleccion)
                if coincidentes.empty:
                    st.warning("Ninguna regla coincide con esa canasta. Prueba con otros productos.")
                else:
                    st.dataframe(coincidentes, width="stretch", hide_index=True)
    elif A.pipeline is None:
        st.info("El formulario se activará cuando el Integrante 2 suba `models/pipeline_final.joblib`.",
                icon=":material/hourglass_top:")
    else:
        modo = st.segmented_control("Forma de ingreso", ["Formulario", "Archivo CSV"], default="Formulario")

        if modo == "Archivo CSV":
            st.download_button("Descargar plantilla CSV", utils.plantilla_csv(A.esquema),
                               file_name="plantilla_registros.csv", mime="text/csv", icon=":material/download:")
            archivo = st.file_uploader(f"Sube un CSV (máx. {fmt_num(utils.MAX_FILAS_CSV)} filas)", type=["csv"])
            if archivo is not None:
                try:
                    crudo = utils.leer_csv_subido(archivo.getvalue())
                    X = utils.validar_registros(crudo, A.esquema)
                    with st.spinner("Calculando predicciones…"):
                        res = utils.predecir(A.pipeline, X, A.clase_positiva, umbral, A.tecnica)
                    salida = pd.concat([crudo.reset_index(drop=True), res], axis=1)
                    st.success(f"{fmt_num(len(salida))} registros evaluados correctamente.", icon=":material/check_circle:")
                    st.dataframe(salida, width="stretch", hide_index=True)
                    st.download_button("Descargar resultados", salida.to_csv(index=False).encode("utf-8"),
                                       file_name="predicciones.csv", mime="text/csv")
                except utils.ErrorValidacion as e:
                    mostrar_errores(e.errores)
                except utils.ErrorPrediccion as e:
                    mostrar_errores([str(e)])
                except Exception as e:  # cualquier otro caso: aviso claro, la app sigue viva
                    mostrar_errores([f"Error inesperado al procesar el archivo ({e.__class__.__name__}). "
                                     "Revisa el formato con la plantilla."])
        else:
            with st.form("formulario_registro", border=True):
                entradas = {}
                columnas_form = st.columns(3)
                for i, campo in enumerate(A.esquema):
                    with columnas_form[i % 3]:
                        etiqueta = eje(campo.nombre, UNIDADES)
                        if campo.tipo in ("categorico", "booleano"):
                            opciones = campo.categorias
                            indice = opciones.index(campo.sugerido) if campo.sugerido in opciones else None
                            entradas[campo.nombre] = st.selectbox(etiqueta, opciones, index=indice,
                                                                  placeholder="Selecciona una opción")
                        else:
                            sugerido = "" if campo.sugerido is None else (
                                str(int(round(campo.sugerido))) if campo.tipo == "entero" else str(round(campo.sugerido, 4)))
                            entradas[campo.nombre] = st.text_input(
                                etiqueta, value=sugerido,
                                help=f"Rango permitido: {utils.describir_rango(campo)}"
                                     + (" · puede quedar vacío" if campo.permite_vacio else ""),
                                placeholder=utils.describir_rango(campo),
                            )
                enviado = st.form_submit_button("Predecir", type="primary", icon=":material/play_arrow:")
            if enviado:
                try:
                    X = utils.validar_registros(pd.DataFrame([entradas]), A.esquema)
                    res = utils.predecir(A.pipeline, X, A.clase_positiva, umbral, A.tecnica)
                    mostrar_resultado_individual(res)
                except utils.ErrorValidacion as e:
                    mostrar_errores(e.errores)
                except utils.ErrorPrediccion as e:
                    mostrar_errores([str(e)])
                except Exception as e:
                    mostrar_errores([f"Error inesperado ({e.__class__.__name__}). Revisa los valores ingresados."])
