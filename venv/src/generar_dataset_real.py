r"""
Genera un dataset (latencia, cpu_usage, rps, concurrencia, memoria_disponible_mb,
cola_disco, cola_procesador, red_bytes_seg) a partir de:
  1. El archivo .jtl que produce JMeter (-l resultados.jtl)
  2. El log de recursos del servidor, capturado con el comando nativo de Windows:
       typeperf "\Processor(_Total)\% Processor Time" ^
                "\Memory\Available MBytes" ^
                "\PhysicalDisk(_Total)\Avg. Disk Queue Length" ^
                "\System\Processor Queue Length" ^
                "\Network Interface(*)\Bytes Total/sec" ^
                -si 1 -o cpu_log.csv
     (corrido en el servidor, en paralelo a la prueba JMeter)
     Nota: puedes usar solo el primer contador (CPU) si quieres, el script
     detecta automaticamente cuantos contadores incluiste.

Salida: dataset_real.csv - una fila por cada segundo de la prueba, con todas
        las columnas de recursos que hayas capturado

ACUMULACION AUTOMATICA:
    Si el archivo de salida ya existe, el script NO lo sobrescribe: le suma
    las filas de la corrida actual a las que ya habia, eliminando filas
    duplicadas exactas (por ejemplo si corres el script dos veces sobre los
    mismos .jtl/cpu_log.csv por error). Asi puedes ir acumulando distintas
    corridas de JMeter (distintos niveles de carga) en un solo CSV sin tener
    que concatenar nada a mano.
    Si quieres empezar de cero, borra el dataset_real.csv antes de correr
    el script.

Uso:
    python3 generar_dataset_real.py resultados.jtl cpu_log.csv dataset_real.csv

Nota sobre zonas horarias:
    typeperf guarda la hora LOCAL del servidor Windows (normalmente UTC en
    instancias EC2 nuevas). El .jtl de JMeter usa epoch UTC. Si el dataset
    final sale vacio (0 filas), ajusta OFFSET_HORAS mas abajo (ej. -5 si el
    servidor esta en otra zona horaria distinta a UTC).
"""

import os
import sys
import re
import pandas as pd

OFFSET_HORAS = 0  # ajustar si el servidor Windows no esta en UTC

# Mapeo de palabras clave en el nombre del contador de typeperf -> nombre de columna final
PATRONES_METRICA = [
    (r"Processor\(_Total\)\\% Processor Time", "cpu_usage"),
    (r"Memory\\Available MBytes", "memoria_disponible_mb"),
    (r"PhysicalDisk.*Avg\. Disk Queue Length", "cola_disco"),
    (r"System\\Processor Queue Length", "cola_procesador"),
    (r"Network Interface", "red_bytes_seg"),  # puede haber varias interfaces, se suman
]


def cargar_jtl(path_jtl: str) -> pd.DataFrame:
    """Carga el .jtl (CSV estandar de JMeter) y deja segundo (epoch) + latencia (ms) + concurrencia."""
    df = pd.read_csv(path_jtl)
    col_tiempo = "timeStamp" if "timeStamp" in df.columns else "timestamp"
    col_latencia = "elapsed" if "elapsed" in df.columns else "Latency"

    df["segundo"] = (df[col_tiempo] // 1000).astype(int)
    df = df.rename(columns={col_latencia: "latencia"})

    columnas = ["segundo", "latencia"]
    if "allThreads" in df.columns:
        df = df.rename(columns={"allThreads": "concurrencia"})
        columnas.append("concurrencia")
    else:
        print("[AVISO] El .jtl no tiene columna 'allThreads' (concurrencia). "
              "Verifica que el listener guarde esa columna (deberia venir por defecto).")

    return df[columnas]


def _nombre_columna_final(nombre_contador: str) -> str:
    """Dado el header crudo de typeperf (ej. '\\\\SERVER\\Processor(_Total)\\% Processor Time'),
    devuelve el nombre de columna amigable segun PATRONES_METRICA, o un nombre generico
    si no coincide con ningun patron conocido."""
    for patron, nombre_final in PATRONES_METRICA:
        if re.search(patron, nombre_contador):
            return nombre_final
    # Nombre generico como fallback: usa la ultima parte despues del ultimo backslash
    return nombre_contador.split("\\")[-1].strip().lower().replace(" ", "_")


def cargar_typeperf(path_cpu: str) -> pd.DataFrame:
    """
    Carga el CSV que genera 'typeperf', soportando 1 o varios contadores a la vez.
    La primera columna es fecha/hora local; el resto son metricas (una por contador).
    Si hay varias columnas que mapean al mismo nombre final (ej. varias interfaces
    de red), se suman en una sola columna.
    """
    df = pd.read_csv(path_cpu)
    col_tiempo = df.columns[0]
    columnas_metricas = list(df.columns[1:])

    df["dt"] = pd.to_datetime(df[col_tiempo], errors="coerce")
    df = df.dropna(subset=["dt"])
    df["dt"] = df["dt"] + pd.Timedelta(hours=OFFSET_HORAS)

    epoch = pd.Timestamp("1970-01-01")
    df["segundo"] = ((df["dt"] - epoch) // pd.Timedelta(seconds=1)).astype(int)

    # Mapear cada columna cruda a su nombre final amigable
    resultado = pd.DataFrame({"segundo": df["segundo"]})
    nombres_asignados = {}
    for col_cruda in columnas_metricas:
        nombre_final = _nombre_columna_final(col_cruda)
        valores = pd.to_numeric(df[col_cruda], errors="coerce")
        if nombre_final in nombres_asignados:
            resultado[nombre_final] = resultado[nombre_final].fillna(0) + valores.fillna(0)
        else:
            resultado[nombre_final] = valores
            nombres_asignados[nombre_final] = col_cruda

    metricas_finales = list(nombres_asignados.keys())
    resultado = resultado.dropna(subset=metricas_finales, how="all")

    print(f"Metricas detectadas en {path_cpu}: {metricas_finales}")
    return resultado


def construir_dataset(df_jtl: pd.DataFrame, df_recursos: pd.DataFrame) -> pd.DataFrame:
    """Agrupa por segundo: rps = conteo de peticiones, latencia = promedio,
    concurrencia = promedio de hilos activos, y cada metrica de recursos = promedio."""
    agregaciones = {"latencia": ("latencia", "mean"), "rps": ("latencia", "count")}
    if "concurrencia" in df_jtl.columns:
        agregaciones["concurrencia"] = ("concurrencia", "mean")

    agg_latencia = df_jtl.groupby("segundo").agg(**agregaciones).reset_index()

    columnas_metricas = [c for c in df_recursos.columns if c != "segundo"]
    agg_recursos = df_recursos.groupby("segundo")[columnas_metricas].mean().reset_index()

    dataset = pd.merge(agg_latencia, agg_recursos, on="segundo", how="inner")

    columnas_finales = ["latencia", "rps"]
    if "concurrencia" in dataset.columns:
        columnas_finales.append("concurrencia")
    columnas_finales += columnas_metricas

    return dataset[columnas_finales]


def cargar_dataset_previo(path_salida: str):
    """Si ya existe un dataset_real.csv en path_salida, lo carga para acumular.
    Devuelve None si no existe, esta vacio, o no se puede leer."""
    if not os.path.exists(path_salida):
        return None
    try:
        df_previo = pd.read_csv(path_salida)
    except Exception as e:
        print(f"[AVISO] No se pudo leer el dataset previo en '{path_salida}' ({e}). "
              "Se generara uno nuevo desde cero.")
        return None
    if df_previo.empty:
        return None
    return df_previo


def combinar_con_previo(dataset_nuevo: pd.DataFrame, df_previo: pd.DataFrame) -> pd.DataFrame:
    """Concatena el dataset de la corrida actual con el acumulado previo,
    alineando columnas y eliminando filas duplicadas exactas."""
    columnas_nuevo = list(dataset_nuevo.columns)
    columnas_previo = list(df_previo.columns)

    columnas_comunes = [c for c in columnas_nuevo if c in columnas_previo]
    columnas_solo_nuevo = [c for c in columnas_nuevo if c not in columnas_previo]
    columnas_solo_previo = [c for c in columnas_previo if c not in columnas_nuevo]

    if columnas_solo_nuevo or columnas_solo_previo:
        print("\n[AVISO] Las columnas de esta corrida no coinciden exactamente con las "
              "del dataset acumulado. Se conservan solo las columnas en comun para "
              "poder unirlas:")
        if columnas_solo_nuevo:
            print(f"  Solo en la corrida nueva (se descartan): {columnas_solo_nuevo}")
        if columnas_solo_previo:
            print(f"  Solo en el dataset previo (se descartan): {columnas_solo_previo}")
        print("  Si quieres conservarlas todas, borra dataset_real.csv y vuelve a "
              "generar desde cero con corridas que capturen las mismas metricas.")

    combinado = pd.concat(
        [df_previo[columnas_comunes], dataset_nuevo[columnas_comunes]],
        ignore_index=True,
    )

    filas_antes = len(combinado)
    combinado = combinado.drop_duplicates().reset_index(drop=True)
    duplicados_eliminados = filas_antes - len(combinado)
    if duplicados_eliminados > 0:
        print(f"\n[INFO] Se eliminaron {duplicados_eliminados} filas duplicadas "
              "(probablemente de una corrida repetida sobre los mismos archivos).")

    print(f"\n[INFO] Acumulando dataset: {len(df_previo)} filas previas + "
          f"{len(dataset_nuevo)} filas de esta corrida -> {len(combinado)} filas totales")

    return combinado


def main():
    if len(sys.argv) != 4:
        print("Uso: python3 generar_dataset_real.py <resultados.jtl> <cpu_log.csv> <salida.csv>")
        sys.exit(1)

    path_jtl, path_cpu, path_salida = sys.argv[1], sys.argv[2], sys.argv[3]

    df_jtl = cargar_jtl(path_jtl)
    df_recursos = cargar_typeperf(path_cpu)

    print(f"Rango de segundos en el .jtl: {df_jtl['segundo'].min()} - {df_jtl['segundo'].max()}")
    print(f"Rango de segundos en el cpu_log: {df_recursos['segundo'].min()} - {df_recursos['segundo'].max()}")

    dataset_nuevo = construir_dataset(df_jtl, df_recursos)

    if len(dataset_nuevo) == 0:
        print("\n[AVISO] Esta corrida dio 0 filas (los rangos de segundos de arriba no se solapan).")
        print("Esto casi siempre es un desfase de zona horaria.")
        print("Ajusta OFFSET_HORAS al inicio del script y vuelve a correr.")
        sys.exit(1)

    df_previo = cargar_dataset_previo(path_salida)

    if df_previo is not None:
        dataset_final = combinar_con_previo(dataset_nuevo, df_previo)
    else:
        dataset_final = dataset_nuevo

    dataset_final.to_csv(path_salida, index=False)

    print(f"\nDataset generado: {path_salida}")
    print(f"Filas totales acumuladas: {len(dataset_final)}")
    print(dataset_final.describe())


if __name__ == "__main__":
    main()
