# Clasificador del nivel de producción petrolera

Proyecto académico con datos abiertos de SENER, `pandas`, `scikit-learn`, `Streamlit` y Groq API.

## Dataset seleccionado

**Producción de Hidrocarburos (2026)** — Secretaría de Energía (SENER), categoría Energía.

Página oficial: https://www.datos.gob.mx/dataset/produccion_hidrocarburos_2026

Recurso de marzo 2026 (vista previa de las columnas):
https://www.datos.gob.mx/dataset/produccion_hidrocarburos_2026/resource/99848f75-5d58-4740-9a29-a84d80e41700/view/c24d0ce6-92e2-4284-bb29-9f17fed0e969

Descarga el CSV del recurso de producción por pozo y guárdalo en esta carpeta como:

`produccion_hidrocarburos.csv`

La vista previa oficial muestra, entre otras, estas columnas: producción de petróleo, condensado, agua, gas asociado y gas no asociado.

## Planteamiento del problema

Clasificar el nivel relativo de producción petrolera de pozos productores como **Bajo** o **Alto**, a partir de cuatro mediciones complementarias: producción de condensado, producción de agua, gas asociado y gas no asociado. La clase se define comparando la producción de petróleo de cada registro con la mediana de los pozos con producción positiva del archivo.

Esto es una clasificación del nivel observado, no una predicción del volumen del mes siguiente.

## Variables

- **X1:** `produccion_condensado_bls`
- **X2:** `produccion_agua_bls`
- **X3:** `gas_asociado_mmpc`
- **X4:** `gas_no_asociado_mmpc`
- **y:** `nivel_produccion_petroleo` (0 = Baja, 1 = Alta), derivada de `produccion_petroleo_bls`.

El script excluye filas con valores faltantes, infinitos o negativos en las variables seleccionadas y registros con producción petrolera igual a cero. Las clases se comparan entre pozos productores.

## Instalación y ejecución local

Se recomienda crear el proyecto en una carpeta local fuera de OneDrive.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python entrenar.py
streamlit run app.py
```

El entrenamiento compara Random Forest, Extra Trees y Gradient Boosting con validación cruzada, evalúa el mejor en una partición de prueba del 20% y guarda `modelo_energia.pkl`. El resultado real de `accuracy_score` aparece en la terminal; no debe suponerse ni alterarse. Si es inferior a 80%, el requisito todavía no está cumplido y se debe revisar el dataset o replantear las variables.

## Configurar Groq

Para trabajar localmente, crea `.streamlit/secrets.toml` a partir de `.streamlit/secrets.toml.example` y agrega tu clave. No subas `secrets.toml` a GitHub.

En Streamlit Community Cloud, agrega `GROQ_API_KEY` en **App settings → Secrets**.

La app consulta los modelos disponibles en Groq en tiempo de ejecución y selecciona uno de texto, priorizando Llama cuando está disponible.

## Publicar

1. Sube el proyecto y el archivo CSV de datos no sensibles al repositorio (o utiliza el medio aprobado por el docente para distribuirlo).
2. No subas `secrets.toml` ni tu API key.
3. En Streamlit Community Cloud, selecciona el repositorio, rama y `app.py`.
4. Configura `GROQ_API_KEY` en Secrets.
5. Incluye `modelo_energia.pkl` en el repositorio después de ejecutar `python entrenar.py`, porque la app lo carga al iniciar. El archivo se genera localmente y debe corresponder al CSV con el que se hicieron las pruebas.

## Nota sobre el resultado

El accuracy depende del CSV concreto descargado y de su calidad. El código informa la métrica medida en prueba; no garantiza de antemano 80%. Para la exposición, utilicen el valor que aparezca al ejecutar el entrenamiento.
