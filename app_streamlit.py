"""
BIOALERTA PANAMA 
"""

import html
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import bioalerta_dashboard as base

nucleo = base.nucleo
GUARDADO = nucleo.CARPETA_RESULTADOS / "datos_gbif_guardados.csv"
AZUL = nucleo.AZUL
NARANJA = nucleo.NARANJA
OSCURO = "#12204a"

st.set_page_config(
    page_title=f"{base.NOMBRE_PRODUCTO} | Fauna amenazada",
    page_icon="🐆",
    layout="wide",
)

ESTILO = f"""
<style>
  .block-container {{ padding-top: 1.4rem; max-width: 1400px; }}
  #MainMenu, footer {{ visibility: hidden; }}

  .hero {{
    background: linear-gradient(120deg, {OSCURO} 0%, #1d3f8f 55%, {AZUL} 100%);
    border-radius: 18px; padding: 28px 34px; color: white; margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(18,32,74,.25);
  }}
  .hero h1 {{ margin: 0; font-size: 2.2rem; font-weight: 800; color: white; }}
  .hero p  {{ margin: 6px 0 0; font-size: 1.05rem; color: #d3ddf7; }}
  .hero .etiqueta {{
    display: inline-block; background: rgba(255,255,255,.16);
    border-radius: 20px; padding: 3px 12px; font-size: .78rem;
    margin-top: 12px; margin-right: 6px; color: #fff;
  }}

  .kpi {{
    background: white; border-radius: 14px; padding: 16px 20px;
    border: 1px solid #e3e8f4; box-shadow: 0 2px 8px rgba(18,32,74,.06);
    border-top: 4px solid {AZUL}; height: 100%;
  }}
  .kpi.alerta {{ border-top-color: {NARANJA}; }}
  .kpi .valor {{ font-size: 2rem; font-weight: 800; color: {OSCURO}; line-height: 1.1; }}
  .kpi .texto {{ font-size: .85rem; color: #5a6585; margin-top: 4px; }}

  .tarjeta {{
    background: white; border-radius: 14px; padding: 18px 22px;
    border: 1px solid #e3e8f4; box-shadow: 0 2px 8px rgba(18,32,74,.06);
    color: #1f2a4a; line-height: 1.55; font-size: .98rem;
  }}
  .tarjeta.accion {{ border-left: 6px solid {NARANJA}; background: #fff8f3; }}
  .tarjeta.conclusion {{ border-left: 6px solid {AZUL}; background: #f5f8ff; }}
  .tarjeta h4 {{ margin: 0 0 8px; color: {OSCURO}; }}

  .chip {{
    display: inline-block; border-radius: 16px; padding: 4px 12px;
    margin: 3px 6px 3px 0; font-size: .85rem; font-weight: 600; color: #1f2a4a;
  }}

  div[data-baseweb="tab-list"] {{ gap: 6px; }}
  button[data-baseweb="tab"] {{
    background: #eef2fb; border-radius: 10px 10px 0 0; padding: 10px 20px;
    font-weight: 700;
  }}
  button[data-baseweb="tab"] p {{ color: #1f2a4a !important; }}
  button[data-baseweb="tab"][aria-selected="true"] {{ background: {AZUL}; }}
  button[data-baseweb="tab"][aria-selected="true"] p {{ color: white !important; }}
</style>
"""
st.markdown(ESTILO, unsafe_allow_html=True)


# datos y calculos (en cache para que el filtro sea rapido)

@st.cache_data(show_spinner=False)
def datos_limpios(marca_de_tiempo):
    """Lee el CSV guardado y lo limpia con Pandas."""
    return nucleo.limpiar_datos(pd.read_csv(GUARDADO, low_memory=False))


@st.cache_data(show_spinner="Aplicando la IA...")
def calcular(especies, marca_de_tiempo):
    df = datos_limpios(marca_de_tiempo)
    df_f = df[df["nombre_comun"].isin(especies)]
    analisis, anual, tabla_ia, cuota, conclusion = base.analizar_todo(df_f)
    pagina = base.construir_html(df_f, analisis, tabla_ia, anual, conclusion)
    tabla = nucleo.tabla_presentable(tabla_ia, con_accion=True)
    return df_f, tabla, conclusion, pagina


def descargar_de_gbif():
    with st.spinner("Consultando la API de GBIF... puede tardar unos minutos."):
        base.obtener_datos_crudos(usar_guardados=False)
    st.cache_data.clear()


def kpi(valor, texto, alerta=False):
    clase = "kpi alerta" if alerta else "kpi"
    return (f'<div class="{clase}"><div class="valor">{valor}</div>'
            f'<div class="texto">{texto}</div></div>')


def colorear_filas(fila):
    color = nucleo.FONDO_NIVEL.get(fila["Prioridad"], "#ffffff")
    return [f"background-color: {color}; color: #1f2a4a"] * len(fila)


# ---------- barra lateral

st.sidebar.markdown(f"## 🐆 {base.NOMBRE_PRODUCTO}")
st.sidebar.caption(base.SLOGAN)
st.sidebar.divider()
st.sidebar.markdown("**Panel de control**")

if st.sidebar.button("🔄 Actualizar datos desde GBIF"):
    descargar_de_gbif()
    st.sidebar.success("¡Datos actualizados desde GBIF!")

if not GUARDADO.exists():
    descargar_de_gbif()

marca = GUARDADO.stat().st_mtime
todas = list(nucleo.ESPECIES)
elegidas = st.sidebar.multiselect(
    "Filtrar por especie:", options=todas, default=todas)

st.sidebar.divider()
st.sidebar.caption(
    "Los datos vienen únicamente de la API de GBIF. Al cambiar el filtro, "
    "el análisis y la IA se recalculan.")
st.sidebar.caption(f"👥 {base.EQUIPO}")

# ---------- encabezado

st.markdown(f"""
<div class="hero">
  <h1>🐆 {html.escape(base.NOMBRE_PRODUCTO)}</h1>
  <p>{html.escape(base.SLOGAN)}</p>
  <span class="etiqueta">🌎 Datos: API de GBIF</span>
  <span class="etiqueta">🧠 IA: regresión · detección de anomalías · K-Means</span>
  <span class="etiqueta">🇵🇦 Fauna amenazada de Panamá</span>
</div>
""", unsafe_allow_html=True)

if not elegidas:
    st.warning("Elige al menos una especie en la barra lateral.")
    st.stop()

df_f, tabla, conclusion, pagina = calcular(tuple(elegidas), marca)

if df_f.empty:
    st.warning("No hay registros para las especies elegidas.")
    st.stop()

# ---------- indicadores

n_alerta = int(tabla["Prioridad"].isin(["ZONA CIEGA", "ALTA"]).sum())
pct_humana = (df_f["tipo_monitoreo"] == nucleo.TIPO_HUMANO).mean() * 100

c1, c2, c3, c4 = st.columns(4)
c1.markdown(kpi(f"{len(df_f):,}", "registros analizados"), unsafe_allow_html=True)
c2.markdown(kpi(df_f["nombre_comun"].nunique(), "especies monitoreadas"),
            unsafe_allow_html=True)
c3.markdown(kpi(n_alerta, "provincias en zona ciega o prioridad alta", alerta=True),
            unsafe_allow_html=True)
c4.markdown(kpi(f"{pct_humana:.0f}%", "observación humana (ciencia ciudadana)"),
            unsafe_allow_html=True)

st.write("")

pestana_1, pestana_2, pestana_3 = st.tabs([
    "📊 Dashboard",
    "🚨 Prioridad y acciones",
    "📋 Datos limpios",
])

with pestana_1:
    st.download_button(
        "⬇️ Descargar este dashboard (HTML)",
        data=pagina.encode("utf-8"),
        file_name="dashboard_fauna_panama.html",
        mime="text/html",
    )
    if hasattr(st, "iframe"):          # Streamlit nuevo
        st.iframe(pagina, height=4700)
    else:                              # Streamlit antiguo
        components.html(pagina, height=4700, scrolling=True)

with pestana_2:
    st.subheader("¿Dónde hay que monitorear primero?")

    chips = ""
    for nivel in ["ZONA CIEGA", "ALTA"]:
        for prov in tabla.loc[tabla["Prioridad"] == nivel, "Provincia / comarca"]:
            fondo = nucleo.FONDO_NIVEL.get(nivel, "#eee")
            chips += (f'<span class="chip" style="background:{fondo}">'
                      f'{html.escape(str(prov))} · {nivel.title()}</span>')
    if chips:
        st.markdown(chips, unsafe_allow_html=True)
        st.write("")

    columnas_tabla = [c for c in tabla.columns if c != "Acción recomendada"]
    st.dataframe(
        tabla[columnas_tabla].style.apply(colorear_filas, axis=1),
        hide_index=True,
    )

    st.markdown("#### 🎯 Acción recomendada por provincia")
    provincia = st.selectbox(
        "Elige una provincia o comarca:",
        tabla["Provincia / comarca"].tolist(),
        label_visibility="collapsed",
    )
    fila = tabla[tabla["Provincia / comarca"] == provincia].iloc[0]
    st.markdown(
        f'<div class="tarjeta accion"><h4>{html.escape(str(provincia))} · '
        f'{html.escape(str(fila["Cobertura"]))}</h4>'
        f'{html.escape(str(fila["Acción recomendada"]))}</div>',
        unsafe_allow_html=True)

    st.write("")
    st.markdown("#### 📝 Conclusión del análisis")
    cuerpo = html.escape(conclusion).replace("\n", "<br>")
    st.markdown(f'<div class="tarjeta conclusion">{cuerpo}</div>',
                unsafe_allow_html=True)

with pestana_3:
    st.subheader("Registros limpios con Pandas")
    st.caption(f"{len(df_f):,} registros · datos provenientes de la API de GBIF")
    st.dataframe(df_f, hide_index=True)
    st.download_button(
        "⬇️ Descargar los datos filtrados (CSV)",
        data=df_f.to_csv(index=False).encode("utf-8-sig"),
        file_name="fauna_panama_filtrado.csv",
        mime="text/csv",
    )