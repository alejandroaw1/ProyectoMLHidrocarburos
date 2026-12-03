import joblib
import pandas as pd
import numpy as np

from entrenar import (
    cargar_csv,
    convertir_numerico,
    FEATURES,
    TARGET,
    CSV_PATH
)

# 1. Cargar datos y modelo
df = cargar_csv(CSV_PATH)
artefacto = joblib.load("modelo_energia.pkl")

modelo = artefacto["model"]
umbral = float(artefacto["threshold"])

# 2. Limpiar los datos igual que en el entrenamiento
for col in FEATURES + [TARGET]:
    df[col] = convertir_numerico(df[col])

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES + [TARGET])

df = df[(df[FEATURES + [TARGET]] >= 0).all(axis=1)]
df = df[df[TARGET] > 0].copy()

# 3. Mostrar distribución de clases reales
df["clase_real"] = (df[TARGET] >= umbral).astype(int)

print("\n========== DISTRIBUCIÓN REAL ==========")
print(df["clase_real"].value_counts().rename(
    index={0: "Producción baja", 1: "Producción alta"}
))

# 4. Buscar registros dentro de los rangos del dashboard
maximos = {
    col: max(float(df[col].quantile(0.99)), 1.0)
    for col in FEATURES
}

mascara = pd.Series(True, index=df.index)

for col in FEATURES:
    mascara &= df[col] <= maximos[col]

candidatos = df[
    (df["clase_real"] == 0) & mascara
].copy()

print("\nRegistros candidatos:", len(candidatos))

# 5. Evaluar los registros SIN modificar sus valores
if len(candidatos) > 0:

    X = candidatos[FEATURES]
    predicciones = modelo.predict(X)

    probabilidades = modelo.predict_proba(X)
    indice_baja = list(modelo.classes_).index(0)

    candidatos["prediccion"] = predicciones
    candidatos["probabilidad_baja"] = probabilidades[:, indice_baja]

    # Buscar los que realmente clasifica como producción baja
    resultados = candidatos[candidatos["prediccion"] == 0]

    if not resultados.empty:

        mejor = resultados.sort_values(
            "probabilidad_baja",
            ascending=False
        ).iloc[0]

        print("\n✅ COMBINACIÓN ENCONTRADA")
        print("\nIntroduce estos valores en Streamlit:\n")

        for col in FEATURES:
            print(f"{col}: {mejor[col]}")

        print(f"\nProducción real: {mejor[TARGET]:.2f} barriles")
        print(f"Umbral: {umbral:.2f} barriles")
        print(
            f"Probabilidad de producción baja: "
            f"{mejor['probabilidad_baja'] * 100:.2f}%"
        )

    else:
        print("\n⚠️ Ningún registro fue clasificado como bajo.")

        mejor = candidatos.sort_values(
            "probabilidad_baja",
            ascending=False
        ).iloc[0]

        print("\nRegistro más cercano a producción baja:")
        for col in FEATURES:
            print(f"{col}: {mejor[col]}")

        print(
            f"\nProbabilidad de clase baja: "
            f"{mejor['probabilidad_baja'] * 100:.2f}%"
        )

        print("\nDistribución de predicciones:")
        print(pd.Series(predicciones).value_counts())

else:
    print("No existen registros candidatos dentro del rango del dashboard.")