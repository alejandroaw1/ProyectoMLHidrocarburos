from __future__ import annotations

import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

MODEL_PATH = "modelo_energia.pkl"

st.set_page_config(
    page_title="Energía | Clasificador de producción petrolera",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def cargar_artefacto():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "No se encontró modelo_energia.pkl. Ejecuta primero: python entrenar.py"
        )
    return joblib.load(MODEL_PATH)


def obtener_api_key() -> str | None:
    try:
        valor = st.secrets.get("GROQ_API_KEY")
        if valor:
            return str(valor)
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def seleccionar_modelo_groq(cliente: Groq) -> str | None:
    """Consulta los modelos disponibles y selecciona uno de texto en tiempo de ejecución."""
    modelos = cliente.models.list().data
    excluidos = ("whisper", "guard", "tts", "playai", "embed", "vision")
    activos = [m.id for m in modelos if not any(x in m.id.lower() for x in excluidos)]
    if not activos:
        return None
    return next((m for m in activos if "llama" in m.lower()), activos[0])


try:
    artefacto = cargar_artefacto()
except Exception as exc:
    st.error(str(exc))
    st.stop()

modelo = artefacto["model"]
features = artefacto["features"]
display_names = artefacto["display_names"]
feature_stats = artefacto["feature_stats"]

st.title("⚡ Sistema de análisis de producción de hidrocarburos")
st.write(
    "Clasificación del nivel de producción petrolera por pozo mediante "
    "**Machine Learning** y generación de recomendaciones con **Groq API**."
)
st.info(
    "La clasificación estima si un pozo productor se encuentra por debajo o por encima "
    "de la mediana observada en el conjunto de entrenamiento. No representa una predicción "
    "del volumen del mes siguiente ni sustituye una evaluación técnica."
)

st.sidebar.header("📊 Datos de producción")
st.sidebar.caption("Introduce las mediciones complementarias del pozo.")

valores = {}

for col in features:
    stats = feature_stats[col]

    minimo = float(stats["min"])
    maximo = float(max(stats["max"], minimo + 1.0))

    default = float(
        min(max(stats["default"], 0.0), maximo)
    )

    paso = max((maximo - minimo) / 200.0, 0.01)

    valores[col] = st.sidebar.number_input(
        label=display_names[col],
        min_value=0.0,
        value=default,
        step=paso,
        format="%.3f",
        help=(
            f"Rango histórico: {minimo:,.3f} "
            f"a {maximo:,.3f}. "
            "Puedes escribir manualmente el valor."
        ),
        key=f"input_{col}"
    )

st.subheader("📌 Resumen del modelo")
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy de prueba", f"{artefacto['accuracy'] * 100:.1f}%")
col2.metric("Registros de entrenamiento", f"{artefacto['records_used']:,}")
col3.metric("Algoritmo seleccionado", artefacto["algorithm"])

if artefacto["accuracy"] < 0.80:
    st.warning(
        "El modelo entrenado no alcanzó el 80% de accuracy en los datos de prueba. "
        "No presentes el requisito como cumplido."
    )

st.divider()

if st.button("🔍 Clasificar nivel de producción", type="primary", use_container_width=True):
    datos_entrada = pd.DataFrame([{col: valores[col] for col in features}])
    prediccion = int(modelo.predict(datos_entrada)[0])
    probabilidades = modelo.predict_proba(datos_entrada)[0]
    indice = list(modelo.classes_).index(prediccion)
    confianza = float(probabilidades[indice])
    etiqueta = artefacto["class_names"][prediccion]

    st.subheader("📈 Resultado de la clasificación")
    a, b = st.columns([2, 1])
    with a:
        if prediccion == 1:
            st.success(f"**{etiqueta}**")
        else:
            st.warning(f"**{etiqueta}**")
        st.write(
            "El resultado indica la categoría relativa estimada por el modelo a partir "
            "de las mediciones ingresadas."
        )
    with b:
        st.metric("Probabilidad de la clase predicha", f"{confianza * 100:.1f}%")
        st.progress(confianza)

    tabla_prob = pd.DataFrame(
        {
            "Categoría": [artefacto["class_names"][int(c)] for c in modelo.classes_],
            "Probabilidad": [float(p) for p in probabilidades],
        }
    )
    st.dataframe(
        tabla_prob.style.format({"Probabilidad": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )

    if artefacto.get("feature_importances"):
        st.subheader("Variables con mayor influencia en el modelo")
        importancias = pd.DataFrame(
            {
                "Variable": [display_names[c] for c in features],
                "Importancia": [artefacto["feature_importances"].get(c, 0.0) for c in features],
            }
        ).sort_values("Importancia", ascending=False)
        st.bar_chart(importancias.set_index("Variable"))

    st.subheader("🤖 Recomendaciones estratégicas con Groq")
    api_key = obtener_api_key()
    if not api_key:
        st.warning(
            "No se encontró GROQ_API_KEY. Configúrala en .streamlit/secrets.toml "
            "o en los Secrets de Streamlit Community Cloud. La clasificación ML sí está disponible."
        )
    else:
        try:
            cliente = Groq(api_key=api_key)
            with st.spinner("Consultando un modelo de texto disponible en Groq..."):
                modelo_groq = seleccionar_modelo_groq(cliente)
                if not modelo_groq:
                    st.warning("No se encontraron modelos de texto disponibles en Groq.")
                else:
                    detalle = "\n".join(
                        f"- {display_names[c]}: {valores[c]:,.3f}" for c in features
                    )
                    prompt = f"""Analiza este resultado de una herramienta académica de apoyo al sector energético en México.

Datos de entrada:
{detalle}

Clasificación ML: {etiqueta}
Probabilidad estimada de la clase: {confianza:.1%}
Umbral de producción petrolera usado para separar las clases: {artefacto['threshold']:,.3f} barriles.

Redacta en español una recomendación breve con estas secciones:
1. Interpretación: explica qué significa la clasificación sin inventar causas ni afirmar que es un pronóstico futuro.
2. Recomendaciones operativas generales: propone 2 o 3 acciones de análisis/seguimiento que deban validar especialistas.
3. Impacto social y ambiental: menciona medidas para favorecer continuidad energética, uso responsable de recursos, monitoreo ambiental y comunicación con comunidades.
4. Limitaciones: aclara que el resultado depende de los datos históricos y que no sustituye una evaluación de ingeniería.

No inventes datos del pozo, ubicación, empresa ni condiciones de seguridad. No des instrucciones para intervenir físicamente instalaciones."""
                    respuesta = cliente.chat.completions.create(
                        model=modelo_groq,
                        messages=[
                            {
                                "role": "system",
                                "content": "Eres un analista del sector energético. Sé prudente, claro y basado únicamente en los datos proporcionados.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.35,
                        max_tokens=900,
                    )
                    st.caption(f"Modelo de texto disponible seleccionado: `{modelo_groq}`")
                    st.markdown(respuesta.choices[0].message.content)
        except Exception as exc:
            st.warning(
                "No se pudo generar la recomendación mediante Groq. Revisa la API key, "
                f"la conectividad o los límites de la cuenta. Detalle: `{exc}`"
            )

st.caption(
    "Fuente de datos: Secretaría de Energía (SENER), Plataforma Nacional de Datos Abiertos. "
    "Esta aplicación es un prototipo académico."
)
