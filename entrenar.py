"""Entrena un clasificador del nivel de producción petrolera por pozo.

Entrada esperada: produccion_hidrocarburos.csv, descargado del conjunto
"Producción de Hidrocarburos (2026)" de SENER en datos.gob.mx.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

CSV_PATH = Path("produccion_hidrocarburos.csv")
MODEL_PATH = Path("modelo_energia.pkl")
RANDOM_STATE = 42

# Variables predictoras: cuatro magnitudes distintas de la producción de petróleo.
FEATURES = [
    "produccion_condensado_bls",
    "produccion_agua_bls",
    "gas_asociado_mmpc",
    "gas_no_asociado_mmpc",
]
TARGET = "produccion_petroleo_bls"

DISPLAY_NAMES = {
    "produccion_condensado_bls": "Producción de condensado (barriles)",
    "produccion_agua_bls": "Producción de agua (barriles)",
    "gas_asociado_mmpc": "Gas asociado (MMPC)",
    "gas_no_asociado_mmpc": "Gas no asociado (MMPC)",
}


def normalizar_columna(nombre: object) -> str:
    """Quita acentos y convierte encabezados a snake_case."""
    texto = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode("ascii")
    texto = texto.strip().lower()
    texto = re.sub(r"\[[^\]]*\]", "", texto)  # quita unidades entre corchetes
    texto = re.sub(r"[^a-z0-9]+", "_", texto).strip("_")
    return texto


def cargar_csv(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Descarga el CSV oficial y guárdalo con ese nombre "
            "en la misma carpeta que entrenar.py."
        )
    try:
        df = pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(ruta, sep=None, engine="python", encoding="latin-1")

    df.columns = [normalizar_columna(c) for c in df.columns]

    # Algunos archivos muestran el encabezado descriptivo y otros el identificador.
    alias = {
        "produccion_de_petroleo_bls": "produccion_petroleo_bls",
        "produccion_de_petroleo": "produccion_petroleo_bls",
        "produccion_petroleo": "produccion_petroleo_bls",
        "produccion_de_condensado_bls": "produccion_condensado_bls",
        "produccion_de_condensado": "produccion_condensado_bls",
        "produccion_condensado": "produccion_condensado_bls",
        "produccion_de_agua_bls": "produccion_agua_bls",
        "produccion_de_agua": "produccion_agua_bls",
        "produccion_agua": "produccion_agua_bls",
        "gas_asociado": "gas_asociado_mmpc",
        "gas_no_asociado": "gas_no_asociado_mmpc",
    }
    df = df.rename(columns={c: alias[c] for c in df.columns if c in alias})
    return df


def convertir_numerico(serie: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")
    texto = serie.astype(str).str.strip().str.replace("\u00a0", "", regex=False)
    # Los archivos tabulares del portal suelen usar punto decimal y coma de miles.
    texto = texto.str.replace(",", "", regex=False)
    return pd.to_numeric(texto, errors="coerce")


def main() -> None:
    print("\n=== MODELO PREDICTIVO DE PRODUCCIÓN PETROLERA ===")
    try:
        df = cargar_csv(CSV_PATH)
    except Exception as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    requeridas = FEATURES + [TARGET]
    faltantes = [col for col in requeridas if col not in df.columns]
    if faltantes:
        print("No se encontraron todas las columnas necesarias.")
        print(f"Columnas faltantes: {faltantes}")
        print(f"Columnas detectadas: {df.columns.tolist()}")
        print("Revisa que descargaste el recurso de producción por pozo de SENER.")
        sys.exit(1)

    filas_originales = len(df)
    for col in requeridas:
        df[col] = convertir_numerico(df[col])

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=requeridas).copy()
    # Los volúmenes negativos no representan mediciones válidas para este ejercicio.
    df = df[(df[requeridas] >= 0).all(axis=1)].copy()
    filas_limpias = len(df)

    # Se modelan pozos con producción petrolera positiva.
    df = df[df[TARGET] > 0].copy()
    if len(df) < 30:
        print(
            f"Solo quedaron {len(df)} registros con producción petrolera positiva. "
            "Se recomienda descargar otro periodo o más recursos del mismo conjunto SENER."
        )
        sys.exit(1)

    # El objetivo es relativo: baja (< mediana) o alta (>= mediana) entre pozos productores.
    umbral = float(df[TARGET].median())
    if not np.isfinite(umbral) or umbral <= 0:
        print("No fue posible calcular un umbral válido para la variable objetivo.")
        sys.exit(1)

    y = (df[TARGET] >= umbral).astype(int)
    X = df[FEATURES].astype(float)

    conteos = y.value_counts().sort_index()
    if len(conteos) != 2 or int(conteos.min()) < 5:
        print("La variable objetivo no tiene suficientes registros por clase para entrenar.")
        print(conteos.rename(index={0: "Baja", 1: "Alta"}).to_string())
        sys.exit(1)

    print(f"Registros en CSV: {filas_originales:,}")
    print(f"Registros después de limpieza: {filas_limpias:,}")
    print(f"Pozos productores usados: {len(df):,}")
    print(f"Umbral de clasificación: {umbral:,.3f} barriles de petróleo")
    print("Distribución objetivo:")
    print(conteos.rename(index={0: "Baja", 1: "Alta"}).to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    minimo_clase = int(y_train.value_counts().min())
    n_splits = min(5, minimo_clase)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    candidatos = {
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),
    }

    print("\nComparando algoritmos mediante validación cruzada...")
    resultados_cv: dict[str, float] = {}
    for nombre, algoritmo in candidatos.items():
        scores = cross_val_score(algoritmo, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        resultados_cv[nombre] = float(scores.mean())
        print(f"{nombre}: {scores.mean() * 100:.2f}% (± {scores.std() * 100:.2f}%)")

    mejor_nombre = max(resultados_cv, key=resultados_cv.get)
    modelo = candidatos[mejor_nombre]
    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)
    accuracy = float(accuracy_score(y_test, predicciones))
    print(f"\nMejor modelo: {mejor_nombre}")
    print(f"Accuracy de prueba: {accuracy * 100:.2f}%")
    print("\nReporte de clasificación:")
    print(classification_report(y_test, predicciones, target_names=["Baja", "Alta"], zero_division=0))
    print("Matriz de confusión (filas=real, columnas=predicho):")
    print(confusion_matrix(y_test, predicciones))

    importancia = getattr(modelo, "feature_importances_", np.zeros(len(FEATURES)))
    estadisticas = {}
    for col in FEATURES:
        estadisticas[col] = {
            "min": 0.0,
            "max": float(max(df[col].quantile(0.99), 1.0)),
            "default": float(df[col].median()),
        }

    artefacto = {
        "model": modelo,
        "features": FEATURES,
        "display_names": DISPLAY_NAMES,
        "threshold": umbral,
        "accuracy": accuracy,
        "algorithm": mejor_nombre,
        "records_used": int(len(df)),
        "feature_stats": estadisticas,
        "feature_importances": {
            col: float(val) for col, val in zip(FEATURES, importancia)
        },
        "class_names": {0: "Producción baja", 1: "Producción alta"},
    }
    joblib.dump(artefacto, MODEL_PATH)
    print(f"\nModelo exportado correctamente: {MODEL_PATH}")

    if accuracy >= 0.80:
        print("CUMPLE el requisito de accuracy >= 80% en el conjunto de prueba.")
    else:
        print("ADVERTENCIA: el accuracy de prueba es menor al 80%.")
        print("No reportes un porcentaje distinto al obtenido. Revisa datos, clases y variables.")


if __name__ == "__main__":
    main()
