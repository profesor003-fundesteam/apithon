"""
BIOALERTA PANAMA - Motor del dashboard (sin ventanas)
=====================================================
Proyecto Final - Samsung Innovation Campus (Modulo Python)

Este modulo une el analisis de 'avistamientos_fauna_panama.py'
(API de GBIF + Pandas + IA con scikit-learn) con el dashboard HTML
(tarjetas, graficos interactivos y mapa de avistamientos).

Lo usa 'app_streamlit.py'. No se ejecuta solo.
Debe estar en la MISMA carpeta que los otros dos archivos.
"""

import html
import importlib.util
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PERSONALIZACION 
# ============================================================

NOMBRE_PRODUCTO = "BioAlerta Panamá"
SLOGAN = "Panel de alerta temprana para el monitoreo de fauna amenazada"
EQUIPO = "Proyecto estudiantil · Samsung Innovation Campus 2026"
MAX_PUNTOS_MAPA = 6000

AZUL_OSCURO = "#0f1b4d"
AZUL = "#257de0"


# ============================================================
# CARGA DEL ANALISIS
# ============================================================

def cargar_nucleo():
    """Importa el analisis aunque el archivo se llame '... (1).py' o '.py.py'."""
    carpeta = Path(__file__).resolve().parent
    candidatos = [
        p for p in carpeta.glob("avistamientos_fauna_panama*.py")
        if p.resolve() != Path(__file__).resolve()
    ]
    if not candidatos:
        raise ImportError(
            "No encuentro 'avistamientos_fauna_panama.py'. Debe estar en la "
            f"misma carpeta que este archivo: {carpeta}"
        )
    candidato = max(candidatos, key=lambda p: p.stat().st_mtime)
    spec = importlib.util.spec_from_file_location("nucleo_fauna", candidato)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    # Los resultados siempre quedan junto a este archivo
    modulo.CARPETA_RESULTADOS = carpeta / "resultados_gbif"
    return modulo


nucleo = cargar_nucleo()

# Rango aproximado de Panama: descarta coordenadas erroneas en el mapa
LON_MIN, LON_MAX = nucleo.LON_MIN, nucleo.LON_MAX
LAT_MIN, LAT_MAX = nucleo.LAT_MIN, nucleo.LAT_MAX

COLUMNAS_GUARDADAS = [
    "gbifID", "nombre_comun", "nombre_cientifico_consultado", "scientificName",
    "year", "month", "stateProvince", "basisOfRecord",
    "decimalLatitude", "decimalLongitude",
]


# ============================================================
# PIPELINE: API -> Pandas -> IA -> archivos -> dashboard
# ============================================================

def obtener_datos_crudos(usar_guardados=True):
    """Lee los datos guardados o los descarga de la API de GBIF."""
    carpeta = nucleo.CARPETA_RESULTADOS
    carpeta.mkdir(exist_ok=True)
    guardado = carpeta / "datos_gbif_guardados.csv"

    if usar_guardados and guardado.exists():
        print(f"Usando los datos ya descargados ({guardado.name}).")
        return pd.read_csv(guardado, low_memory=False)

    print("Descargando datos desde la API de GBIF...")
    crudo = nucleo.descargar_datos_gbif(nucleo.ESPECIES, nucleo.LIMITE_POR_ESPECIE)
    if crudo.empty:
        raise RuntimeError("GBIF no devolvió datos. Revisa tu conexión a internet.")
    crudo = crudo[[c for c in COLUMNAS_GUARDADAS if c in crudo.columns]]
    crudo.to_csv(guardado, index=False, encoding="utf-8-sig")
    print(f"Datos guardados en {guardado.name} (la próxima vez será más rápido).")
    return crudo


def analizar_todo(df):
    """Pandas + IA sobre un DataFrame limpio (sirve para cualquier filtro)."""
    analisis = nucleo.analizar_datos(df)
    anual = nucleo.detectar_anios_atipicos(analisis["por_anio"])
    tabla_ia, cuota = nucleo.modelo_prioridad_provincias(analisis["provincia_anio"])
    conclusion = nucleo.generar_conclusion(analisis, tabla_ia)
    return analisis, anual, tabla_ia, cuota, conclusion


def ejecutar_pipeline(usar_guardados=True):
    crudo = obtener_datos_crudos(usar_guardados)

    print("\nLimpiando datos con Pandas...")
    df = nucleo.limpiar_datos(crudo)
    if df.empty:
        raise RuntimeError("No quedaron registros después de la limpieza.")

    print("Analizando y aplicando modelos de IA...")
    analisis, anual, tabla_ia, cuota, conclusion = analizar_todo(df)

    nucleo.mostrar_resumen(df, analisis, tabla_ia, anual)
    nucleo.guardar_resultados(df, analisis, tabla_ia, anual, cuota)

    print("\nCreando el dashboard HTML...")
    ruta_html = generar_dashboard(df, analisis, tabla_ia, anual, conclusion)
    print(f"Dashboard listo: {ruta_html}")

    return {
        "df": df, "analisis": analisis, "tabla_ia": tabla_ia, "anual": anual,
        "conclusion": conclusion, "html": ruta_html,
    }


# ============================================================
# DASHBOARD HTML
# ============================================================

def _limpio(valor):
    """Convierte numpy/NaN en tipos que JSON entiende."""
    if valor is None:
        return None
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating, float)):
        return None if (math.isnan(valor) or math.isinf(valor)) else float(valor)
    if isinstance(valor, (np.bool_,)):
        return bool(valor)
    return valor


def _datos_del_dashboard(df, analisis, tabla_ia, anual, conclusion):
    especies = analisis["por_especie"]
    orden_global = list(nucleo.ESPECIES)  # color fijo por especie
    mitad = (nucleo.ANIO_INICIAL + nucleo.ANIO_FINAL) // 2

    # ----- tabla de prioridad
    filas = []
    for _, f in tabla_ia.iterrows():
        filas.append({
            "provincia": f["provincia"],
            "registros": _limpio(f["registros"]),
            "cuota_ini": _limpio(f.get("cuota_inicial")),
            "cuota_rec": _limpio(f.get("cuota_reciente")),
            "cambio": _limpio(f.get("cambio_relativo_pct")),
            "recientes": _limpio(f["registros_recientes"]),
            "puntaje": _limpio(f.get("puntaje")),
            "prioridad": f["prioridad"],
            "estado": f["cobertura"],
            "accion": f["accion_recomendada"],
        })

    # ----- mapa de calor provincia x anio (solo provincias con mas datos)
    matriz = analisis["provincia_anio"].head(16)
    heat = {
        "prov": list(matriz.index),
        "years": [int(c) for c in matriz.columns],
        "m": [[int(v) for v in fila] for fila in matriz.values],
    }

    # ----- mapa de puntos
    mapa = {"disponible": False}
    if {"decimalLatitude", "decimalLongitude"} <= set(df.columns):
        pts = df.dropna(subset=["decimalLatitude", "decimalLongitude"])
        pts = pts[
            pts["decimalLongitude"].between(LON_MIN, LON_MAX)
            & pts["decimalLatitude"].between(LAT_MIN, LAT_MAX)
        ]
        if len(pts) > 0:
            total_mapa = len(pts)
            muestra = pts.sample(min(MAX_PUNTOS_MAPA, total_mapa), random_state=1)
            indice = {n: i for i, n in enumerate(orden_global)}
            lista = [
                [round(float(r.decimalLatitude), 4), round(float(r.decimalLongitude), 4),
                 indice[r.nombre_comun], int(r.year), r.provincia_limpia]
                for r in muestra.itertuples()
            ]
            etiquetas = []
            conocidas = pts[pts["provincia_limpia"] != "Sin provincia"]
            for prov, g in conocidas.groupby("provincia_limpia"):
                if len(g) >= nucleo.MIN_REGISTROS_PROVINCIA:
                    etiquetas.append({
                        "n": prov,
                        "lat": round(float(g["decimalLatitude"].median()), 3),
                        "lon": round(float(g["decimalLongitude"].median()), 3),
                    })
            mapa = {
                "disponible": True,
                "bbox": [
                    round(float(pts["decimalLongitude"].min()) - 0.15, 3),
                    round(float(pts["decimalLongitude"].max()) + 0.15, 3),
                    round(float(pts["decimalLatitude"].min()) - 0.15, 3),
                    round(float(pts["decimalLatitude"].max()) + 0.15, 3),
                ],
                "pts": lista,
                "etq": etiquetas,
                "total": int(total_mapa),
                "muestra": len(lista),
            }

    # ----- tarjetas (KPI)
    kpis = {
        "registros": int(len(df)),
        "especies": int(df["nombre_comun"].nunique()),
        "ciegas": int((tabla_ia["prioridad"] == "ZONA CIEGA").sum()),
        "alta": int((tabla_ia["prioridad"] == "ALTA").sum()),
        "humana": int(round(analisis["concentracion"]["pct_humana"])),
    }

    # ----- conclusion en vinetas
    vinetas, nota = [], []
    for linea in conclusion.splitlines()[2:]:
        if linea.startswith("• "):
            vinetas.append(html.escape(linea[2:]))
        elif linea.startswith("    - ") and vinetas:
            vinetas[-1] += "<br>→ " + html.escape(linea[6:])
        elif linea.startswith("NOTA") or nota:
            if linea.strip():
                nota.append(html.escape(linea.strip()))

    return {
        "nombre": NOMBRE_PRODUCTO,
        "slogan": SLOGAN,
        "equipo": EQUIPO,
        "fecha": date.today().strftime("%d/%m/%Y"),
        "anio_ini": nucleo.ANIO_INICIAL,
        "anio_fin": nucleo.ANIO_FINAL,
        "periodo_a": f"{nucleo.ANIO_INICIAL}–{mitad}",
        "periodo_b": f"{mitad + 1}–{nucleo.ANIO_FINAL}",
        "kpis": kpis,
        "conclusion": vinetas,
        "nota": " ".join(nota),
        "anual": {
            "years": [int(v) for v in anual["year"]],
            "counts": [int(v) for v in anual["cantidad_registros"]],
            "atipico": [bool(v) for v in anual["atipico"]],
            "cambio": [_limpio(v) for v in anual["cambio_pct"]],
        },
        "especies": [
            {"n": r.nombre_comun, "v": int(r.cantidad_registros),
             "i": orden_global.index(r.nombre_comun)}
            for r in especies.itertuples()
        ],
        "fuente": [
            {"n": r.tipo_monitoreo, "v": int(r.cantidad_registros)}
            for r in analisis["por_tipo"].itertuples()
        ],
        "umbral": nucleo.UMBRAL_SUBREPORTADO,
        "tabla": filas,
        "heat": heat,
        "mapa": mapa,
        "min_registros": nucleo.MIN_REGISTROS_PROVINCIA,
    }


def construir_html(df, analisis, tabla_ia, anual, conclusion):
    """Devuelve el dashboard como texto HTML (un solo archivo autonomo)."""
    datos = _datos_del_dashboard(df, analisis, tabla_ia, anual, conclusion)
    texto = json.dumps(datos, ensure_ascii=False, default=_limpio)
    texto = texto.replace("</", "<\\/")
    pagina = PLANTILLA_HTML.replace("__TITULO__", html.escape(NOMBRE_PRODUCTO))
    return pagina.replace("__DATOS__", texto)


def generar_dashboard(df, analisis, tabla_ia, anual, conclusion):
    pagina = construir_html(df, analisis, tabla_ia, anual, conclusion)
    ruta = nucleo.CARPETA_RESULTADOS / "dashboard_fauna_panama.html"
    ruta.write_text(pagina, encoding="utf-8")
    return ruta


PLANTILLA_HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITULO__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<style>
  :root{
    --azul:#257de0; --azul-osc:#0f1b4d; --nar:#f47230; --ama:#f2a600;
    --txt:#191919; --gris:#666; --borde:#e3e6ee; --fondo:#f4f6fb; --card:#fff;
  }
  *{box-sizing:border-box}
  body{margin:0;font-family:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;
       background:var(--fondo);color:var(--txt);line-height:1.5}
  .hero{background:linear-gradient(135deg,#0b1546 0%,#14298f 60%,#257de0 130%);
        color:#fff;padding:44px 24px 70px}
  .wrap{max-width:1160px;margin:0 auto}
  .hero small{letter-spacing:.14em;text-transform:uppercase;opacity:.8;font-size:12px}
  .hero h1{margin:8px 0 6px;font-size:clamp(30px,5vw,50px);line-height:1.1}
  .hero p{margin:0;font-size:clamp(15px,2vw,19px);opacity:.92;max-width:680px}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));
        gap:14px;margin-top:30px}
  .kpi{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.22);
       border-radius:14px;padding:16px 18px;backdrop-filter:blur(4px)}
  .kpi b{display:block;font-size:34px;line-height:1.1}
  .kpi span{font-size:13px;opacity:.88}
  main{margin-top:-40px;padding:0 24px 40px}
  .card{background:var(--card);border:1px solid var(--borde);border-radius:16px;
        padding:22px 24px;margin-bottom:20px;box-shadow:0 2px 10px rgba(20,41,143,.05)}
  h2{margin:0 0 4px;font-size:20px}
  .sub{margin:0 0 14px;color:var(--gris);font-size:14px}
  .grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}
  .grid2 .card{margin-bottom:0}
  .conc ul{margin:8px 0 0;padding-left:20px}
  .conc li{margin:7px 0}
  .nota{margin-top:12px;padding:12px 14px;border-radius:10px;background:#f1f5fd;
        border-left:4px solid var(--azul);font-size:13.5px;color:#334}
  table{width:100%;border-collapse:collapse;font-size:14px}
  th{background:var(--azul);color:#fff;text-align:center;padding:10px 8px;font-weight:600;
     position:sticky;top:0}
  th:first-child,td:first-child{text-align:left;padding-left:14px}
  th:last-child,td:last-child{text-align:left}
  td{padding:9px 8px;border-bottom:1px solid var(--borde);text-align:center}
  tr:hover td{background:#f8faff}
  td:first-child{font-weight:600}
  .badge{display:inline-block;min-width:78px;padding:3px 10px;border-radius:999px;
         font-weight:700;font-size:12.5px}
  .b-ALTA{background:#fde3d6;color:#9a3412}.b-MEDIA{background:#fdf0cc;color:#7a5200}
  .b-BAJA{background:#dcebfb;color:#1e4a8a}.b-INSUF{background:#eee;color:#555}
  .b-ZONA{background:#f6c9c9;color:#8a1c1c}
  .neg{color:#c2410c;font-weight:600}.pos{color:#1e4a8a;font-weight:600}
  .legend{display:flex;flex-wrap:wrap;gap:8px 16px;margin:0 0 10px;font-size:13px;color:#333}
  .legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;
            vertical-align:-1px}
  .leg-btn{border:1px solid var(--borde);background:#fff;border-radius:999px;padding:4px 12px;
           cursor:pointer;font:inherit;font-size:13px;color:#222}
  .leg-btn.off{opacity:.38;text-decoration:line-through}
  svg{width:100%;height:auto;display:block}
  .ax{font-size:11.5px;fill:#666}.axt{font-size:12px;fill:#444}
  .lab{font-size:12px;fill:#222}.val{font-size:12px;fill:#222;font-weight:600}
  .halo{paint-order:stroke;stroke:#fff;stroke-width:3px;stroke-linejoin:round}
  .scale{display:flex;align-items:center;gap:8px;font-size:12px;color:#666;margin-top:8px}
  .scale div{height:10px;width:160px;border-radius:6px;
             background:linear-gradient(90deg,#eaf2fc,#0b3a7a)}
  .flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}
  .step{border:1px solid var(--borde);border-radius:14px;padding:16px;background:#fbfcff}
  .step .n{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;
           background:var(--azul);color:#fff;font-weight:700;margin-bottom:8px}
  .step h3{margin:0 0 4px;font-size:16px}
  .step p{margin:0 0 8px;font-size:13.5px;color:#444}
  .tag{display:inline-block;font-size:12px;background:#e8f0fc;color:#1e4a8a;border-radius:6px;
       padding:2px 8px;margin:2px 4px 0 0}
  footer{text-align:center;color:#777;font-size:13px;padding:10px 24px 40px}
  #tip{position:fixed;pointer-events:none;background:#14192e;color:#fff;font-size:12.5px;
       padding:7px 10px;border-radius:8px;box-shadow:0 4px 14px rgba(0,0,0,.25);
       display:none;z-index:9;max-width:260px}
  .vacio{padding:30px;text-align:center;color:#777;background:#f6f7fb;border-radius:10px}
  @media(max-width:560px){.grid2{grid-template-columns:1fr}}
</style>
</head>
<body>
<header class="hero"><div class="wrap">
  <small id="equipo"></small>
  <h1 id="nombre"></h1>
  <p id="slogan"></p>
  <div class="kpis" id="kpis"></div>
</div></header>

<main><div class="wrap">

  <section class="card conc" id="conclusion">
    <h2>Conclusión: ¿dónde hay que reforzar el monitoreo?</h2>
    <p class="sub" id="rango"></p>
    <ul id="vinetas"></ul>
    <div class="nota" id="nota"></div>
  </section>

  <section class="card">
    <h2>Prioridad de monitoreo por provincia o comarca</h2>
    <p class="sub">La <b>prioridad</b> es una señal relativa calculada con regresión lineal y K-Means:
       no es un estado de conservación. La <b>cobertura</b> indica si hay datos suficientes y recientes.
       <b>Cuota</b> = porcentaje de los registros del país en cada mitad del período.
       <b>Cambio relativo</b> = variación porcentual de esa cuota.</p>
    <div style="overflow:auto"><table id="tabla"></table></div>
  </section>

  <section class="card">
    <h2>Mapa de avistamientos</h2>
    <p class="sub" id="mapa-sub"></p>
    <div class="legend" id="mapa-leg"></div>
    <div id="mapa"></div>
  </section>

  <div class="grid2">
    <section class="card">
      <h2>Registros por año</h2>
      <p class="sub">Los puntos naranja son años atípicos para la IA: su <b>cambio porcentual</b>
        respecto al año anterior es inusual, aunque no sea el pico más alto. Pasa el cursor para ver el dato.</p>
      <div class="legend"><span><i style="background:#257de0"></i>Registros por año</span>
        <span><i style="background:#f47230"></i>Año atípico (IA)</span></div>
      <div id="g-anual"></div>
    </section>
    <section class="card">
      <h2>Cambio relativo de la cuota</h2>
      <p class="sub">Compara la cuota de la primera y la segunda mitad del período. Naranja: la provincia pierde peso relativo en los registros.</p>
      <div id="g-cambio"></div>
    </section>
    <section class="card">
      <h2>Grupos de prioridad (K-Means)</h2>
      <p class="sub">Izquierda = pierde registros. Abajo = pocos registros recientes. Lo más preocupante está abajo a la izquierda.</p>
      <div class="legend"><span><i style="background:#f47230"></i>Prioridad ALTA</span>
        <span><i style="background:#f2a600"></i>MEDIA</span><span><i style="background:#257de0"></i>BAJA</span></div>
      <div id="g-grupos"></div>
    </section>
    <section class="card">
      <h2>Registros por especie</h2>
      <p class="sub">Cantidad de avistamientos descargados de GBIF por especie.</p>
      <div id="g-especies"></div>
    </section>
    <section class="card">
      <h2>Cobertura por provincia: zonas ciegas</h2>
      <p class="sub">Dónde casi no se está monitoreando la fauna amenazada.</p>
      <div class="legend"><span><i style="background:#ec4647"></i>Zona ciega (0 registros)</span>
        <span><i style="background:#f47230"></i>Sub-reportada</span>
        <span><i style="background:#257de0"></i>Con registros</span></div>
      <div id="g-cobertura"></div>
    </section>
    <section class="card">
      <h2>Origen de los registros</h2>
      <p class="sub">Quién aporta los datos. Si casi todo es observación humana, el monitoreo depende de visitantes y voluntarios.</p>
      <div id="g-fuente"></div>
    </section>
  </div>

  <section class="card" style="margin-top:20px">
    <h2>Registros por provincia y año</h2>
    <p class="sub">Más oscuro = más registros. Las franjas claras muestran dónde y cuándo se dejó de observar.</p>
    <div id="g-heat"></div>
    <div class="scale">menos <div></div> más registros</div>
  </section>

  <section class="card">
    <h2>Cómo funciona</h2>
    <p class="sub">De los datos abiertos a una recomendación concreta.</p>
    <div class="flow">
      <div class="step"><div class="n">1</div><h3>Datos reales</h3>
        <p>Descarga automática de avistamientos desde la API abierta de GBIF, sin claves ni registro.</p>
        <span class="tag">API GBIF</span><span class="tag">requests</span></div>
      <div class="step"><div class="n">2</div><h3>Limpieza y análisis</h3>
        <p>Unifica provincias, quita duplicados y agrupa por año, especie, provincia y tipo de registro.</p>
        <span class="tag">Pandas</span></div>
      <div class="step"><div class="n">3</div><h3>Inteligencia artificial</h3>
        <p>Detecta tendencias, años atípicos y agrupa las provincias por prioridad de monitoreo.</p>
        <span class="tag">scikit-learn</span><span class="tag">K-Means</span><span class="tag">Isolation Forest</span></div>
      <div class="step"><div class="n">4</div><h3>Decisión</h3>
        <p>Un panel claro para que ONG y autoridades ambientales sepan dónde reforzar la conservación.</p>
        <span class="tag">Dashboard</span><span class="tag">Streamlit</span></div>
    </div>
  </section>
</div></main>

<footer id="pie"></footer>
<div id="tip"></div>

<script id="datos" type="application/json">__DATOS__</script>
<script>
const D = JSON.parse(document.getElementById('datos').textContent);
const C = {azul:'#257de0', nar:'#f47230', ama:'#f2a600', grid:'#e6e8ee'};
const ESP_COL = ['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647'];
const NIV_COL = {ALTA:C.nar, MEDIA:C.ama, BAJA:C.azul, 'DATOS INSUFICIENTES':'#999', 'ZONA CIEGA':'#ec4647'};
const fmt = n => Number(n).toLocaleString('es-PA');
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const $ = s => document.querySelector(s);

/* ---------- tooltip ---------- */
const tip = $('#tip');
document.addEventListener('mousemove', e => {
  const el = e.target.closest ? e.target.closest('[data-tip]') : null;
  if (!el) { tip.style.display = 'none'; return; }
  tip.innerHTML = el.getAttribute('data-tip').split('|').map(esc).join('<br>');
  tip.style.display = 'block';
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
});

function niceTicks(max, n) {
  const raw = (max || 1) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag, step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const t = [];
  for (let v = 0; ; v += step) { t.push(v); if (v >= max) break; }
  return t;
}
const mix = (a, b, t) => 'rgb(' + a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',') + ')';

/* ---------- encabezado, tarjetas y conclusion ---------- */
document.title = D.nombre;
$('#equipo').textContent = D.equipo;
$('#nombre').textContent = D.nombre;
$('#slogan').textContent = D.slogan;
const K = D.kpis;
$('#kpis').innerHTML = [
  [fmt(K.registros), 'registros de fauna analizados'],
  [K.especies, 'especies amenazadas monitoreadas'],
  [K.ciegas, 'zonas ciegas (0 registros)'],
  [K.alta, 'provincias con prioridad ALTA'],
  [K.humana + '%', 'de los registros son observación humana']
].map(k => `<div class="kpi"><b style="${String(k[0]).length > 12 ? 'font-size:24px;padding:5px 0' : ''}">${esc(k[0])}</b><span>${k[1]}</span></div>`).join('');
$('#rango').textContent = `Datos de GBIF entre ${D.anio_ini} y ${D.anio_fin} · generado el ${D.fecha}`;
$('#vinetas').innerHTML = D.conclusion.map(v => `<li>${v}</li>`).join('');
$('#nota').innerHTML = '<b>Importante:</b> ' + D.nota.replace(/^NOTA:\s*/, '');
$('#pie').textContent = D.nombre + ' · ' + D.equipo + ' · Datos: GBIF.org (acceso abierto)';

/* ---------- tabla ---------- */
(function () {
  const pct = v => v === null ? '-' : v.toFixed(1) + '%';
  const cam = v => v === null ? '-' : `<span class="${v < 0 ? 'neg' : 'pos'}">${(v > 0 ? '+' : '') + Math.round(v)}%</span>`;
  let h = '<tr><th>Provincia / comarca</th><th>Registros</th>' +
          `<th>Cuota ${D.periodo_a}</th><th>Cuota ${D.periodo_b}</th>` +
          '<th>Cambio relativo</th><th>Últimos 5 años</th><th>Puntaje</th>' +
          '<th>Prioridad</th><th>Cobertura</th><th>Acción recomendada</th></tr>';
  D.tabla.forEach(r => {
    const cls = r.prioridad === 'DATOS INSUFICIENTES' ? 'INSUF' : (r.prioridad === 'ZONA CIEGA' ? 'ZONA' : r.prioridad);
    h += `<tr><td>${esc(r.provincia)}</td><td>${fmt(r.registros)}</td><td>${pct(r.cuota_ini)}</td><td>${pct(r.cuota_rec)}</td>` +
         `<td>${cam(r.cambio)}</td><td>${fmt(r.recientes)}</td><td>${r.puntaje === null ? '-' : Math.round(r.puntaje)}</td>` +
         `<td><span class="badge b-${cls}">${esc(r.prioridad)}</span></td><td><b>${esc(r.estado)}</b></td><td style="min-width:260px;font-size:13px;color:#444">${esc(r.accion)}</td></tr>`;
  });
  $('#tabla').innerHTML = h;
})();

/* ---------- grafico de linea ---------- */
(function () {
  const yrs = D.anual.years, v = D.anual.counts, at = D.anual.atipico;
  const cambios = D.anual.cambio || [];
  const W = 600, H = 310, m = {l: 56, r: 14, t: 14, b: 32}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const ticks = niceTicks(Math.max(...v), 5), top = ticks[ticks.length - 1];
  const x = i => m.l + iw * i / (yrs.length - 1), y = val => m.t + ih * (1 - val / top);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Registros por año">`;
  ticks.forEach(t => s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="${C.grid}"/>` +
    `<text x="${m.l - 8}" y="${y(t) + 4}" text-anchor="end" class="ax">${fmt(t)}</text>`);
  yrs.forEach((yr, i) => { if (yr % 5 === 0 || i === 0 || i === yrs.length - 1)
    s += `<text x="${x(i)}" y="${H - 10}" text-anchor="middle" class="ax">${yr}</text>`; });
  const linea = v.map((val, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(val).toFixed(1)).join(' ');
  s += `<path d="${linea} L${x(v.length - 1)} ${y(0)} L${x(0)} ${y(0)} Z" fill="${C.azul}" opacity=".08"/>`;
  s += `<path d="${linea}" fill="none" stroke="${C.azul}" stroke-width="2.4" stroke-linejoin="round"/>`;
  v.forEach((val, i) => s += at[i]
    ? `<circle cx="${x(i)}" cy="${y(val)}" r="7" fill="${C.nar}" stroke="#fff" stroke-width="2"/>`
    : `<circle cx="${x(i)}" cy="${y(val)}" r="3.2" fill="${C.azul}" stroke="#fff" stroke-width="1.5"/>`);
  const bw = iw / (yrs.length - 1);
  yrs.forEach((yr, i) => {
    const c = cambios[i];
    const textoCambio = (c === null || c === undefined) ? '' :
      `|Cambio vs año anterior: ${c > 0 ? '+' : ''}${(c * 100).toFixed(1)}%`;
    s += `<rect x="${x(i) - bw / 2}" y="${m.t}" width="${bw}" height="${ih}" fill="transparent" ` +
      `data-tip="${yr}|${fmt(v[i])} registros${textoCambio}${at[i] ? '|Año atípico (IA)' : ''}"/>`;
  });
  $('#g-anual').innerHTML = s + '</svg>';
})();

/* ---------- barras horizontales (reutilizable) ---------- */
function barH(sel, rows, o) {
  o = o || {};
  const rowH = 28, labW = Math.min(o.maxLab || 190, Math.max(...rows.map(r => r.label.length)) * 7 + 16);
  const W = 600, m = {l: labW, r: 56, t: 6, b: 8}, iw = W - m.l - m.r, H = m.t + m.b + rows.length * rowH;
  const vals = rows.map(r => r.value);
  let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  if (lo < 0) lo *= 1.18; hi *= 1.1;
  const x = v => m.l + iw * (v - lo) / (hi - lo), z = x(0);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  rows.forEach((r, i) => {
    const yy = m.t + i * rowH, x1 = Math.min(z, x(r.value)), bw = Math.max(Math.abs(x(r.value) - z), 1.5);
    s += `<text x="${m.l - 8}" y="${yy + rowH / 2 + 4}" text-anchor="end" class="lab">${esc(r.label)}</text>`;
    s += `<rect x="${x1}" y="${yy + 4}" width="${bw}" height="${rowH - 9}" rx="4" fill="${r.color}"/>`;
    const neg = r.value < 0;
    s += `<text x="${neg ? x1 - 6 : x1 + bw + 6}" y="${yy + rowH / 2 + 4}" text-anchor="${neg ? 'end' : 'start'}" class="val">${esc(r.texto)}</text>`;
    s += `<rect x="0" y="${yy}" width="${W}" height="${rowH}" fill="transparent" data-tip="${esc(r.tip)}"/>`;
  });
  if (lo < 0) s += `<line x1="${z}" x2="${z}" y1="${m.t}" y2="${H - m.b}" stroke="#999"/>`;
  $(sel).innerHTML = s + '</svg>';
}

(function () {
  const modeladas = D.tabla.filter(r => r.cambio !== null).sort((a, b) => b.cambio - a.cambio);
  barH('#g-cambio', modeladas.map(r => ({
    label: r.provincia, value: r.cambio, color: r.cambio < 0 ? C.nar : C.azul,
    texto: (r.cambio > 0 ? '+' : '') + Math.round(r.cambio) + '%',
    tip: `${r.provincia}|Cuota: ${r.cuota_ini.toFixed(1)}% → ${r.cuota_rec.toFixed(1)}%|Prioridad ${r.prioridad}`
  })));
  barH('#g-especies', D.especies.map(e => ({
    label: e.n, value: e.v, color: C.azul, texto: fmt(e.v), tip: `${e.n}|${fmt(e.v)} registros`
  })));
  barH('#g-cobertura', D.tabla.slice().sort((a, b) => a.registros - b.registros).map(r => ({
    label: r.provincia, value: r.registros,
    color: r.registros === 0 ? '#ec4647' : (r.registros < D.umbral ? C.nar : C.azul),
    texto: fmt(r.registros), tip: `${r.provincia}|${fmt(r.registros)} registros|${r.estado}`
  })));
  barH('#g-fuente', D.fuente.map(f => ({
    label: f.n, value: f.v, color: C.azul, texto: fmt(f.v), tip: `${f.n}|${fmt(f.v)} registros`
  })), {maxLab: 300});
})();

/* ---------- dispersion de grupos ---------- */
(function () {
  const pts = D.tabla.filter(r => r.prioridad !== 'DATOS INSUFICIENTES' && r.cambio !== null);
  if (!pts.length) return;
  const W = 620, H = 400, m = {l: 62, r: 24, t: 14, b: 46}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const xs = pts.map(p => p.cambio), xlo = Math.min(0, ...xs) - 14, xhi = Math.max(0, ...xs) + 30;
  const ys = pts.map(p => Math.log10(p.recientes + 1));
  const ylo = Math.floor(Math.min(...ys)), yhi = Math.max(Math.ceil(Math.max(...ys)), ylo + 1);
  const x = v => m.l + iw * (v - xlo) / (xhi - xlo), y = l => m.t + ih * (1 - (l - ylo) / (yhi - ylo));
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (let k = ylo; k <= yhi; k++) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(k)}" y2="${y(k)}" stroke="${C.grid}"/>` +
    `<text x="${m.l - 8}" y="${y(k) + 4}" text-anchor="end" class="ax">${fmt(Math.pow(10, k))}</text>`;
  for (let v = Math.ceil(xlo / 20) * 20; v <= xhi; v += 20) s += `<text x="${x(v)}" y="${H - 24}" text-anchor="middle" class="ax">${v > 0 ? '+' : ''}${v}%</text>`;
  s += `<line x1="${x(0)}" x2="${x(0)}" y1="${m.t}" y2="${H - m.b}" stroke="#999" stroke-dasharray="4 4"/>`;
  s += `<text x="${m.l + iw / 2}" y="${H - 4}" text-anchor="middle" class="axt">Cambio relativo de la cuota (%)</text>`;
  s += `<text transform="translate(14 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">Registros últimos 5 años (escala log)</text>`;
  pts.forEach(p => {
    const cx = x(p.cambio), cy = y(Math.log10(p.recientes + 1));
    s += `<circle cx="${cx}" cy="${cy}" r="8" fill="${NIV_COL[p.prioridad]}" stroke="#fff" stroke-width="2" ` +
         `data-tip="${esc(p.provincia)}|Prioridad ${p.prioridad}|Cambio ${Math.round(p.cambio)}%|${fmt(p.recientes)} registros recientes"/>` +
         `<text x="${cx + 12}" y="${cy + 4}" class="lab halo">${esc(p.provincia)}</text>`;
  });
  $('#g-grupos').innerHTML = s + '</svg>';
})();

/* ---------- mapa de calor provincia x anio ---------- */
(function () {
  const P = D.heat.prov, Y = D.heat.years, M = D.heat.m;
  if (!P.length) return;
  const W = 1000, ml = 124, mr = 12, mt = 6, mb = 26, cw = (W - ml - mr) / Y.length, ch = 24, H = mt + mb + P.length * ch;
  const lm = Math.log1p(Math.max(...M.flat()));
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  P.forEach((p, r) => {
    s += `<text x="${ml - 8}" y="${mt + r * ch + ch / 2 + 4}" text-anchor="end" class="lab">${esc(p)}</text>`;
    Y.forEach((yr, c) => {
      const v = M[r][c];
      s += `<rect x="${ml + c * cw}" y="${mt + r * ch}" width="${cw - 1.5}" height="${ch - 1.5}" rx="3" ` +
           `fill="${mix([234, 242, 252], [11, 58, 122], Math.log1p(v) / lm)}" data-tip="${esc(p)} · ${yr}|${fmt(v)} registros"/>`;
    });
  });
  Y.forEach((yr, c) => { if (yr % 5 === 0 || c === Y.length - 1)
    s += `<text x="${ml + c * cw + cw / 2}" y="${H - 8}" text-anchor="middle" class="ax">${yr}</text>`; });
  $('#g-heat').innerHTML = s + '</svg>';
})();

/* ---------- mapa de avistamientos (Leaflet monocromático) ---------- */
(function () {
  const M = D.mapa;
  if (!M.disponible) {
    $('#mapa-sub').textContent = '';
    $('#mapa').innerHTML = '<div class="vacio">No hay coordenadas disponibles.</div>';
    return;
  }

  $('#mapa-sub').textContent =
    `Cada punto es un avistamiento real (muestra de ${fmt(M.muestra)} de ${fmt(M.total)} con coordenadas). ` +
    'Haz zoom, pasa el cursor sobre un punto o usa los botones para filtrar por especie.';

  // Estilo monocromático para el fondo cartográfico
  const stMap = document.createElement('style');
  stMap.textContent = '#mapa .leaflet-tile-pane { filter: grayscale(100%) contrast(95%) opacity(0.55); }';
  document.head.appendChild(stMap);

  const contenedor = $('#mapa');
  contenedor.style.height = '460px';
  contenedor.style.borderRadius = '12px';
  contenedor.style.background = '#f4f6fb';
  contenedor.style.zIndex = '1';

  // preferCanvas: true dibuja los 5,700+ puntos al instante y sin fallos
  const map = L.map('mapa', { preferCanvas: true }).setView([8.538, -80.1], 7);

  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap',
    maxZoom: 18
  }).addTo(map);

  // Mapear índice global -> nombre de especie
  const nombres = {};
  D.especies.forEach(e => { nombres[e.i] = e.n; });

  const capasPorEspecie = {};
  Object.keys(nombres).forEach(idx => {
    capasPorEspecie[idx] = L.layerGroup().addTo(map);
  });

  // Dibujar puntos [lat, lon, indice_especie, anio, provincia]
  M.pts.forEach(p => {
    const lat = Number(p[0]);
    const lon = Number(p[1]);
    const idxEsp = String(p[2]);
    const anio = p[3];
    const prov = p[4];

    if (!capasPorEspecie[idxEsp]) return;

    L.circleMarker([lat, lon], {
      radius: 4,
      fillColor: ESP_COL[Number(idxEsp) % 8],
      color: '#191919',
      weight: 0.4,
      fillOpacity: 0.85
    })
    .bindTooltip(`<b>${esc(nombres[idxEsp])}</b><br>${anio} · ${esc(prov)}`, { direction: 'top' })
    .addTo(capasPorEspecie[idxEsp]);
  });

  // Botones de leyenda ordenados según D.especies
  const leg = $('#mapa-leg'), off = new Set();
  D.especies.forEach(e => {
    const idx = String(e.i);
    const b = document.createElement('button');
    b.className = 'leg-btn';
    b.innerHTML = `<i style="background:${ESP_COL[e.i % 8]};display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px"></i>${esc(e.n)}`;
    b.onclick = () => {
      if (off.has(idx)) {
        off.delete(idx);
        map.addLayer(capasPorEspecie[idx]);
      } else {
        off.add(idx);
        map.removeLayer(capasPorEspecie[idx]);
      }
      b.classList.toggle('off', off.has(idx));
    };
    leg.appendChild(b);
  });

  setTimeout(() => map.invalidateSize(), 250);
})();
</script>
</body>
</html>
"""


