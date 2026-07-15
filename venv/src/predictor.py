r"""
predictor.py

Entrena un modelo que predice la latencia (ms) de un endpoint a partir de
las columnas de recursos disponibles en dataset_real.csv (cpu_usage, rps,
concurrencia, memoria_disponible_mb, cola_disco, cola_procesador,
red_bytes_seg, etc. - lo que hayas capturado con generar_dataset_real.py).

Incluye:
    - Deteccion automatica de features (todas las columnas numericas menos
      'latencia')
    - Eliminacion de valores atipicos en la variable objetivo (IQR)
    - Comparacion de 3 modelos, con ajuste de hiperparametros via
      GridSearchCV para Random Forest

Uso:
    python predictor.py
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "latencia"
RUTA_REAL = "dataset_real.csv"
RUTA_MODELO = "modelo_latencia.pkl"


def cargar_datos():
    """Carga el dataset real y detecta automaticamente las columnas a usar como features
    (todas las numericas excepto la variable objetivo 'latencia')."""
    if not os.path.exists(RUTA_REAL):
        print(f"No se encontro {RUTA_REAL} en la carpeta actual.")
        print("Genera primero el dataset con generar_dataset_real.py")
        sys.exit(1)

    df = pd.read_csv(RUTA_REAL)
    print(f"Cargado {RUTA_REAL}: {len(df)} filas")

    columnas_numericas = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in columnas_numericas if c != TARGET]

    if not features:
        print("No se encontraron columnas numericas para usar como features.")
        sys.exit(1)

    print(f"Features detectados automaticamente: {features}")

    df = df.dropna(subset=features + [TARGET])

    if len(df) < 100:
        print(
            f"[AVISO] Solo tienes {len(df)} filas. Para un modelo mas confiable,"
            " se recomienda tener 200+ filas (segundos de prueba)."
            " Considera correr pruebas JMeter mas largas o con mas variedad"
            " de niveles de carga, y acumular varias corridas en este CSV."
        )

    return df, features


def quitar_atipicos_iqr(df: pd.DataFrame, columna: str, factor: float = 1.5) -> pd.DataFrame:
    """Elimina filas donde 'columna' este fuera del rango [Q1 - factor*IQR, Q3 + factor*IQR]."""
    q1 = df[columna].quantile(0.25)
    q3 = df[columna].quantile(0.75)
    iqr = q3 - q1
    limite_inferior = q1 - factor * iqr
    limite_superior = q3 + factor * iqr

    mask = (df[columna] >= limite_inferior) & (df[columna] <= limite_superior)
    n_eliminados = (~mask).sum()

    print(
        f"\nEliminando atipicos de '{columna}' (rango valido: "
        f"{limite_inferior:.2f} - {limite_superior:.2f})"
    )
    print(f"Filas eliminadas: {n_eliminados} de {len(df)}")

    return df[mask].reset_index(drop=True)


def entrenar_random_forest_con_tuning(X_train, y_train):
    """Busca los mejores hiperparametros de Random Forest con GridSearchCV."""
    param_grid = {
        "n_estimators": [100, 200, 400],
        "max_depth": [4, 8, 12, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    # cv bajo porque con pocos datos reales no conviene exigir demasiados folds
    cv_folds = min(5, max(2, len(X_train) // 10))

    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=cv_folds,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    print(f"\nMejores hiperparametros Random Forest (cv={cv_folds}): {grid.best_params_}")
    print(f"Mejor R2 promedio en validacion cruzada: {grid.best_score_:.4f}")

    return grid.best_estimator_


def entrenar_y_comparar(df: pd.DataFrame, features: list):
    """Entrena varios modelos candidatos (con tuning en Random Forest) y devuelve el de mejor desempeno."""
    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\n--- Entrenando Random Forest con busqueda de hiperparametros ---")
    rf_optimo = entrenar_random_forest_con_tuning(X_train, y_train)

    candidatos = {
        "Regresion Lineal": LinearRegression(),
        "Regresion Polinomica (grado 2)": make_pipeline(
            PolynomialFeatures(degree=2), LinearRegression()
        ),
        "Random Forest (tuned)": rf_optimo,
    }

    resultados = []
    mejores = None
    mejor_r2 = -np.inf

    print("\n--- Comparacion de modelos ---")
    for nombre, modelo in candidatos.items():
        if nombre != "Random Forest (tuned)":
            modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        resultados.append({"modelo": nombre, "MAE": mae, "RMSE": rmse, "R2": r2})
        print(f"{nombre:35s} | MAE: {mae:8.2f} | RMSE: {rmse:8.2f} | R2: {r2:6.4f}")

        if r2 > mejor_r2:
            mejor_r2 = r2
            mejores = (nombre, modelo)

    print(f"\nMejor modelo: {mejores[0]} (R2 = {mejor_r2:.4f})")
    return mejores[1], mejores[0], pd.DataFrame(resultados)


def mostrar_importancia_si_aplica(nombre_modelo: str, modelo, features: list):
    """Si el modelo es Random Forest, muestra la importancia de cada feature."""
    if hasattr(modelo, "feature_importances_"):
        print("\nImportancia de variables:")
        importancias = sorted(
            zip(features, modelo.feature_importances_), key=lambda x: -x[1]
        )
        for feat, imp in importancias:
            print(f"  {feat}: {imp:.4f}")


def predecir_latencia(modelo, features: list, **valores) -> float:
    """Ejemplo de uso del modelo ya entrenado. Pasa los valores por nombre de columna."""
    entrada = pd.DataFrame([[valores[f] for f in features]], columns=features)
    return float(modelo.predict(entrada)[0])


def main():
    df, features = cargar_datos()
    df = quitar_atipicos_iqr(df, TARGET)

    print(f"\nTotal de filas tras limpieza: {len(df)}")
    print(f"Features utilizados: {features}")
    print(df[features + [TARGET]].describe())

    modelo, nombre_modelo, tabla_resultados = entrenar_y_comparar(df, features)
    mostrar_importancia_si_aplica(nombre_modelo, modelo, features)

    joblib.dump({"modelo": modelo, "features": features}, RUTA_MODELO)
    print(f"\nModelo guardado en: {RUTA_MODELO}")

    # Ejemplo de prediccion con los promedios del propio dataset (siempre validos)
    valores_ejemplo = {f: df[f].mean() for f in features}
    pred = predecir_latencia(modelo, features, **valores_ejemplo)
    print(f"\nEjemplo (usando promedios del dataset) -> {valores_ejemplo}")
    print(f"=> latencia estimada: {pred:.2f} ms")


if __name__ == "__main__":
    main()