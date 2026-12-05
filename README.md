# BioAlerta Panamá (BioTrack)

Panel de alerta temprana para el monitoreo y la auditoría de cobertura de fauna
amenazada en Panamá (2000–2025). Proyecto final del módulo de Python de
**Samsung Innovation Campus 2026**.

## Problema

Los registros abiertos de biodiversidad se concentran en áreas de fácil acceso
o con alta actividad turística, lo que genera sesgos de muestreo y "zonas
ciegas" en provincias y comarcas clave. **BioAlerta Panamá** descarga, limpia y
analiza avistamientos reales desde la API abierta de **GBIF** (*Global
Biodiversity Information Facility*) para identificar dónde falta cobertura de
monitoreo y priorizar los esfuerzos de conservación.

## Objetivos

- **General:** Auditar la cobertura de monitoreo de ocho especies de fauna amenazada en Panamá (2000–2025) mediante análisis de cuota relativa e inteligencia artificial para priorizar zonas con pérdida de reporte.
- **Específicos:**
  - Descargar, limpiar y geolocalizar registros históricos de GBIF junto con límites administrativos provinciales/comarcales.
  - Detectar anomalías interanuales y tendencias temporales sin el sesgo del crecimiento global de ciencia ciudadana.
  - Clasificar las provincias y comarcas por prioridad de monitoreo y cobertura en un tablero interactivo.

## Especies monitoreadas

| Nombre común            | Nombre científico          |
| ----------------------- | -------------------------- |
| Águila Harpía           | *Harpia harpyja*           |
| Rana Dorada             | *Atelopus zeteki*          |
| Jaguar                  | *Panthera onca*            |
| Tortuga Carey           | *Eretmochelys imbricata*   |
| Tapir Centroamericano   | *Tapirus bairdii*          |
| Quetzal Resplandeciente | *Pharomachrus mocinno*     |
| Manatí Antillano        | *Trichechus manatus*       |
| Guacamaya Verde         | *Ara ambiguus*             |

## Fuente de datos

- **API de ocurrencias de GBIF**: `https://api.gbif.org/v1/occurrence/search`
  con `country=PA`, `hasCoordinate=true` y el rango de años `2000–2025`.
  No requiere clave ni registro.
- La app guarda los registros descargados en
  `resultados_gbif/datos_gbif_guardados.csv` para no volver a consultar la API
  en cada ejecución.
- **Provincia a partir de coordenadas**: si un registro no trae
  `stateProvince`, la provincia o comarca se deduce de forma aproximada con sus
  coordenadas usando los límites administrativos de
  `panama_provincias.geojson`. Los registros con coordenadas fuera del país o
  en el mar quedan como `Sin provincia`.
- La capa de límites proviene de **geoBoundaries** (`PAN`, `ADM1`,
  simplificada, 2017; datos de OpenStreetMap/Wambacher, licencia ODbL 1.0).
  Esa versión contiene las 13 divisiones de nivel 1 de Panamá.

## Metodología

En lugar de comparar conteos brutos (que crecen artificialmente por el aumento
global de la ciencia ciudadana), el motor calcula la **cuota relativa nacional**
de cada provincia o comarca por año.

1. **Limpieza y estandarización (Pandas)**: normaliza variantes ortográficas de
   las provincias y comarcas, convierte el año a número, valida las coordenadas
   y elimina duplicados por `gbifID`. Si falta la provincia, se deduce por
   coordenadas.
2. **Cuota relativa**: para cada mitad del período se calcula qué porcentaje de
   los registros nacionales le corresponde a cada provincia. La tabla compara
   **2000–2012** con **2013–2025**. El *cambio relativo* es la variación
   porcentual entre esas dos cuotas; no son puntos porcentuales. Por ejemplo,
   pasar de 4,4% a 0,4% es un cambio relativo de -90%.
3. **Detección de anomalías (Isolation Forest)**: se aplica al **cambio
   porcentual anual** (cada año contra el anterior), no al conteo. Por eso
   marca 2001, 2002 y 2007 —saltos enormes en años con pocos registros— y no
   los picos de cantidad de 2022–2025, que crecen de forma más regular en
   porcentaje.
4. **Tendencia temporal (regresión lineal)**: calcula la pendiente y la
   proyección de la cuota de cada provincia.
5. **Prioridad (K-Means + reglas de cobertura)**: combina tres componentes en
   escala fija de 0 a 1:
   - caída real de la cuota (60%): 0% de cambio aporta 0 y -100% aporta 1;
     crecer no penaliza;
   - escasez de registros en los últimos 5 años (25%): por debajo de 50
     registros recientes empieza a penalizar;
   - irregularidad interanual (15%): proporción de años del período con al
     menos un registro.

   El puntaje final va de 0 a 100 y K-Means lo agrupa en tres niveles; el grupo
   con mayor puntaje promedio se etiqueta como `ALTA`.

### Cómo leer la tabla: prioridad no es lo mismo que cobertura

La tabla muestra dos dimensiones independientes:

| Prioridad             | Significado                                                        |
| --------------------- | ------------------------------------------------------------------ |
| `ZONA CIEGA`          | Ningún registro en GBIF para esa provincia/comarca.                |
| `DATOS INSUFICIENTES` | Tiene entre 1 y 29 registros; no se modela por falta de datos.     |
| `ALTA` / `MEDIA` / `BAJA` | Señal **relativa** de pérdida de cobertura (30 registros o más). |

| Cobertura                 | Significado                                                        |
| ------------------------- | ------------------------------------------------------------------ |
| `ZONA CIEGA CRÍTICA`      | Cero registros.                                                    |
| `SIN REGISTROS RECIENTES` | Tiene datos históricos, pero ninguno en los últimos 5 años.        |
| `SUB-REPORTADA`           | Menos de 50 registros en total.                                    |
| `CON DATOS SUFICIENTES`   | 50 registros o más y al menos uno reciente.                        |

`MIN_REGISTROS_PROVINCIA = 30` define el mínimo para aplicar los modelos. Las
categorías `ALTA`, `MEDIA` y `BAJA` son **relativas**: siempre habrá provincias
en el grupo más alto, aunque todas tengan buena cobertura. La prioridad **no es
un estado de conservación** ni un ranking absoluto.

Ejemplo con los datos actuales: Chiriquí tiene 3.789 registros (66% de la cuota)
y 1.898 recientes, así que su cobertura es `CON DATOS SUFICIENTES` y su
prioridad es `BAJA`. Panamá Oeste tiene 93 registros históricos, ninguno
reciente, y su cuota cae; por eso su prioridad es `ALTA` y su cobertura es
`SIN REGISTROS RECIENTES`. Una dimensión responde "¿cuánto y cuán reciente es
lo que hay?" y la otra "¿está perdiendo peso relativo?".

## Estructura del proyecto

```text
BioTrack_Panama_Samsung/
├── app_streamlit.py               # Interfaz web interactiva en Streamlit
├── bioalerta_dashboard.py         # Datos -> dashboard HTML/Leaflet
├── avistamientos_fauna_panama.py  # ETL (API GBIF), limpieza e IA
├── panama_provincias.geojson      # Límites provinciales (geoBoundaries)
├── requirements.txt               # Dependencias
├── .gitignore
├── README.md
└── resultados_gbif/
    └── datos_gbif_guardados.csv   # Caché local de GBIF
```

Al ejecutar el análisis también se crean en `resultados_gbif/` los CSV, el
Excel, las gráficas PNG y `conclusion.txt`. La app genera además el dashboard
HTML. Esos archivos son salidas generadas y están excluidas de Git.

## Instalación y ejecución

Requiere **Python 3.13** (probado con esa versión).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app_streamlit.py
```

También se puede ejecutar el análisis por consola; descarga los datos desde
GBIF y genera las tablas, el Excel y las gráficas:

```bash
python avistamientos_fauna_panama.py
```

## Resultados que genera

- `prioridad_monitoreo.csv` y `modelo_ia_detalle.csv`: tabla final y detalle
  del modelo.
- `registros_limpios.csv`, `registros_por_anio.csv`,
  `registros_por_especie.csv`, `registros_por_provincia.csv`,
  `registros_por_tipo.csv`, `provincia_por_anio.csv`.
- `resultados_fauna_panama.xlsx`: las mismas tablas con formato.
- `conclusion.txt`.
- `dashboard_fauna_panama.html`: se descarga desde la pestaña **Dashboard** de
  la app (o lo escribe `bioalerta_dashboard.ejecutar_pipeline`).
- Gráficas: `avistamientos_por_anio.png`, `registros_por_especie.png`,
  `registros_por_provincia.png`, `registros_por_tipo.png`,
  `provincia_por_anio.png`, `cambio_cuota_provincias.png`,
  `grupos_ia_provincias.png`, `tabla_prioridad_monitoreo.png`.
  
### Hallazgos principales
El análisis muestra una fuerte concentración geográfica y taxonómica: **Chiriquí** reúne cerca del 66% de los registros nacionales y dos especies (**Quetzal Resplandeciente** y **Águila Harpía**) concentran alrededor del 92%. El modelo clasifica en prioridad **ALTA** a provincias como **Panamá Oeste** (93 registros históricos pero ninguno en los últimos 5 años) y marca como **ZONA CIEGA** o **DATOS INSUFICIENTES** a las comarcas con escaso o nulo muestreo en GBIF.

## Limitaciones

- **GBIF mide registros, no poblaciones.** Menos registros pueden significar
  menos animales, pero también menos observadores o menos datos subidos.
- El sesgo de muestreo es fuerte: en los datos actuales, dos especies (Quetzal
  y Águila Harpía) concentran cerca del 92% de los registros y Chiriquí cerca
  del 66%. Las conclusiones deben leerse como cobertura de monitoreo.
- La cuota es **relativa**. Una provincia bien monitoreada puede "perder peso"
  solo porque otras provincias mejoraron, así que el ranking no es un
  diagnóstico absoluto de conservación.
- K-Means se aplica sobre un único puntaje, por lo que en la práctica agrupa
  los valores en rangos. Las etiquetas `ALTA`, `MEDIA` y `BAJA` son relativas.
- Las provincias con menos de 30 registros no se modelan y aparecen como
  `DATOS INSUFICIENTES`.
- La capa de límites es de 2017 y no incluye la comarca Naso Tjër Di (creada
  en 2020).
- El mapa usa Leaflet y mosaicos de OpenStreetMap, por lo que necesita conexión
  a internet. Se dibuja una muestra de hasta 6.000 puntos.
