"""
predictor.py

Entrena un modelo que predice la latencia (ms) de un endpoint a partir de:
    - cpu_usage: porcentaje de uso de CPU del servidor
    - rps: peticiones por segundo (throughput) en ese instante

Fuente de datos: dataset_real.csv (generado a partir de la prueba JMeter real
mediante generar_dataset_real.py)

Uso:
    python predictor.py
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["cpu_usage", "rps"]
TARGET = "latencia"

RUTA_REAL = "dataset_real.csv"
RUTA_MODELO = "modelo_latencia.pkl"


def cargar_datos() -> pd.DataFrame:
    """Carga el dataset real generado desde la prueba JMeter."""
    if not os.path.exists(RUTA_REAL):
        print(f"No se encontro {RUTA_REAL} en la carpeta actual.")
        print("Genera primero el dataset con generar_dataset_real.py")
        sys.exit(1)

    df = pd.read_csv(RUTA_REAL)
    df = df.dropna(subset=FEATURES + [TARGET])
    print(f"Cargado {RUTA_REAL}: {len(df)} filas")

    if len(df) < 100:
        print(
            f"[AVISO] Solo tienes {len(df)} filas. Para un modelo mas confiable,"
            " se recomienda tener 200+ filas (segundos de prueba)."
            " Considera correr pruebas JMeter mas largas o con mas variedad"
            " de niveles de carga, y acumular varias corridas en este CSV."
        )

    return df


def entrenar_y_comparar(df: pd.DataFrame):
    """Entrena varios modelos candidatos y devuelve el de mejor desempeno."""
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidatos = {
        "Regresion Lineal": LinearRegression(),
        "Regresion Polinomica (grado 2)": make_pipeline(
            PolynomialFeatures(degree=2), LinearRegression()
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42
        ),
    }

    resultados = []
    mejores = None
    mejor_r2 = -np.inf

    print("\n--- Comparacion de modelos ---")
    for nombre, modelo in candidatos.items():
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        resultados.append(
            {"modelo": nombre, "MAE": mae, "RMSE": rmse, "R2": r2}
        )
        print(f"{nombre:35s} | MAE: {mae:8.2f} | RMSE: {rmse:8.2f} | R2: {r2:6.4f}")

        if r2 > mejor_r2:
            mejor_r2 = r2
            mejores = (nombre, modelo)

    print(f"\nMejor modelo: {mejores[0]} (R2 = {mejor_r2:.4f})")
    return mejores[1], mejores[0], pd.DataFrame(resultados)


def mostrar_importancia_si_aplica(nombre_modelo: str, modelo):
    """Si el modelo es Random Forest, muestra la importancia de cada feature."""
    if hasattr(modelo, "feature_importances_"):
        print("\nImportancia de variables:")
        for feat, imp in zip(FEATURES, modelo.feature_importances_):
            print(f"  {feat}: {imp:.4f}")


def predecir_latencia(modelo, cpu_usage: float, rps: float) -> float:
    """Ejemplo de uso del modelo ya entrenado."""
    entrada = pd.DataFrame([[cpu_usage, rps]], columns=FEATURES)
    return float(modelo.predict(entrada)[0])


def main():
    df = cargar_datos()
    print(f"\nTotal de filas: {len(df)}")
    print(df[FEATURES + [TARGET]].describe())

    modelo, nombre_modelo, tabla_resultados = entrenar_y_comparar(df)
    mostrar_importancia_si_aplica(nombre_modelo, modelo)

    joblib.dump(modelo, RUTA_MODELO)
    print(f"\nModelo guardado en: {RUTA_MODELO}")

    ejemplo_cpu, ejemplo_rps = 70.0, 1000.0
    pred = predecir_latencia(modelo, ejemplo_cpu, ejemplo_rps)
    print(
        f"\nEjemplo -> cpu_usage={ejemplo_cpu}%, rps={ejemplo_rps} "
        f"=> latencia estimada: {pred:.2f} ms"
    )


if __name__ == "__main__":
    main()
