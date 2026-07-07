import numpy as np
import pandas as pd

def generar_data_sintetica(n_muestras=1000):
    # Definimos las variables: [Latencia, Uso_CPU, Peticiones_por_seg]
    # Medias y Desviaciones Estándar (ajusta esto según tus datos reales)
    means = [60, 45, 100] 
    stds = [10, 5, 20]
    
    # Matriz de correlación de Pearson (Aquí aplicamos lo que te dijo el ingeniero)
    # Ejemplo: Alta correlación entre CPU y Latencia
    corr_matrix = [
        [1.0, 0.8, 0.6], # Latencia
        [0.8, 1.0, 0.5], # CPU
        [0.6, 0.5, 1.0]  # Peticiones
    ]
    
    # Convertimos correlación a covarianza
    cov_matrix = np.outer(stds, stds) * corr_matrix
    
    # Generamos los datos
    data = np.random.multivariate_normal(means, cov_matrix, n_muestras)
    
    df = pd.DataFrame(data, columns=['latencia', 'cpu_usage', 'rps'])
    
    # Guardamos para usarlo en el predictor
    df.to_csv('data_sintetica.csv', index=False)
    print("Data sintética generada exitosamente en data_sintetica.csv")

if __name__ == "__main__":
    generar_data_sintetica()