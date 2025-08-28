import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.interpolate import interp1d

# Lista de archivos CSV y colores para las gráficas
csv_files = ["CREEP_AMORTIGUADOpod_5.csv", "CREEP_AMORTIGUADOpod_6.csv", "CREEP_AMORTIGUADOpod_7.csv", "CREEP_AMORTIGUADOpod_8.csv", "CREEP_AMORTIGUADOpod_9.csv", ]
colors = ['blue', 'green', 'red', 'purple', 'yellow']

plt.rcParams.update({
    "font.size": 14,          # tamaño base
    "axes.titlesize": 16,     # títulos
    "axes.labelsize": 16,     # nombres de ejes
    "xtick.labelsize": 14,    # números en eje X
    "ytick.labelsize": 14,    # números en eje Y
    "legend.fontsize": 14     # leyenda
})

# Iterar sobre cada archivo y graficar

for i, csv_file in enumerate(csv_files):
    # Cargar CSV, saltando la fila de unidades
    df = pd.read_csv(csv_file, skiprows=[1])

    # Convertir a numérico y luego a array de numpy para evitar errores
    tiempo = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    fuerza = pd.to_numeric(df["Force"], errors='coerce').to_numpy()

    # Graficar valores en bruto de la resistencia vs tiempo
    plt.figure(figsize=(10, 6))
    plt.plot(tiempo, resistencia, label=f'Ensayo completo - Fuerza = 35 N', color=colors[i])
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Resistencia vs Tiempo - Ensayo con Fuerza = 35 N")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
     # Graficar valores en bruto de la resistencia vs fuerza
    plt.figure(figsize=(10, 6))
    plt.plot(fuerza, resistencia, label=f'Ensayo completo con Fuerza = 350 N', color=colors[i])
    plt.xlabel("Fuerza (kN)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Resistencia vs Fuerza - Ensayo con Fuerza = 350 N")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Graficar las tres señales en una única gráfica
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    tiempo = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    plt.plot(tiempo, resistencia, label=f'Medición {i+1}', color=colors[i])

plt.xlabel("Tiempo (s)")
plt.ylabel("Resistencia (Ω)")
plt.title(f"Resistencia vs Tiempo - Ensayo de Creep con Fuerza = 35 N")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    fuerza = pd.to_numeric(df["Force"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    plt.plot(fuerza, resistencia, label=f'Medición {i+1}', color=colors[i])

plt.xlabel("Fuerza (N)")
plt.ylabel("Resistencia (Ω)")
plt.title("Resistencia vs Fuerza - Todas las Mediciones")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Calcular la media de las 3 señales
times = []
resistances = []

for csv_file in csv_files:
    df = pd.read_csv(csv_file, skiprows=[1])
    tiempo = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    times.append(tiempo)
    resistances.append(resistencia)

# Interpolar las señales para alinearlas en un eje común
common_force= np.linspace(min(min(f) for f in times), max(max(f) for f in times), 1000)
interpolated_resistances = [np.interp(common_force, f, r) for f, r in zip(times, resistances)]

# Calcular la media de las resistencias
mean_resistance = np.mean(interpolated_resistances, axis=0)

# Calcular la media de las resistencias sin interpolación - Sería probar y ver cual funciona mejor
# Alinear las señales en el rango común de tiempos
min_length = min(len(f) for f in times)
trimmed_Times = [f[:min_length] for f in times]
trimmed_resistances = [r[:min_length] for r in resistances]

# Calcular la media de las resistencias
common_time = np.mean(trimmed_Times, axis=0)
mean_resistance = np.mean(trimmed_resistances, axis=0)


# Graficar la media de las señales
plt.figure(figsize=(10, 6))
plt.plot(common_time, mean_resistance, label="Media de las Mediciones", color='purple')
plt.xlabel("Tiempo (s)")
plt.ylabel("Resistencia (Ω)")
plt.title("Media de Resistencia vs Tiempo para Creep con Fuerza = 35 N")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Calcular el índice del valor máximo de la resistencia media
max_resistance_index = np.argmax(mean_resistance)

# Filtrar los datos para que comiencen desde el valor máximo
filtered_common_force = common_force[max_resistance_index:]
filtered_mean_resistance = mean_resistance[max_resistance_index:]

# Graficar la media de las señales desde el valor máximo
plt.figure(figsize=(10, 6))
plt.plot(filtered_common_force, filtered_mean_resistance, label="Media de las Mediciones", color= colors[i-4])
plt.xlabel("Fuerza (N)")
plt.ylabel("Resistencia (Ω)")
plt.title("Media de Resistencia vs Fuerza (Desde el Máximo)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

