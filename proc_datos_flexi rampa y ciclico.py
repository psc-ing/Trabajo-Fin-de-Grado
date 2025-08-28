import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.interpolate import interp1d

# Lista de archivos CSV y colores para las gráficas
csv_files = ["Sensor_Flexiforce_Ciclico_500_0,05mmsmodif.csv"]
             #["FLEXIFORCE_Ramp_BUENO.csv", "FLEXIFORCE_Ramp_NV_1.csv", "FLEXIFORCE_Ramp_NV_2.csv", "FLEXIFORCE_Ramp_NV_3.csv", "FLEXIFORCE_Ramp_NV_4.csv", ]
colors = ['blue', 'green', 'red', 'purple', 'yellow']

def calcular_histeresis_carga_descarga(Force, RESISTENCIA, subplot_idx, base_name):
    Force = np.array(Force)
    RESISTENCIA = np.array(RESISTENCIA)

    # Eliminar NaNs
    valid_idx = ~np.isnan(Force) & ~np.isnan(RESISTENCIA)
    Force = Force[valid_idx]
    RESISTENCIA = RESISTENCIA[valid_idx]

    if len(Force) < 3:
        return np.nan

    # Índice del pico
    peak_idx = np.argmax(Force)

    # Separar carga y descarga
    Force_carga = Force[:peak_idx+1]
    RESISTENCIA_carga = RESISTENCIA[:peak_idx+1]
    Force_descarga = Force[peak_idx:]
    RESISTENCIA_descarga = RESISTENCIA[peak_idx:]

    # Agrupar valores duplicados con promedio
    def agrupar_promedio(x, y):
        x_unique, inverse_idx = np.unique(x, return_inverse=True)
        y_avg = np.zeros_like(x_unique, dtype=float)
        for i in range(len(x_unique)):
            y_avg[i] = np.mean(y[inverse_idx == i])
        return x_unique, y_avg

    Force_carga_uniq, RESISTENCIA_carga_avg = agrupar_promedio(Force_carga, RESISTENCIA_carga)
    Force_descarga_uniq, RESISTENCIA_descarga_avg = agrupar_promedio(Force_descarga, RESISTENCIA_descarga)

    # Interpolación sobre rango común
    Force_min = max(np.min(Force_carga_uniq), np.min(Force_descarga_uniq))
    Force_max = min(np.max(Force_carga_uniq), np.max(Force_descarga_uniq))

    if Force_max <= Force_min:
        return np.nan

    Force_comun = np.linspace(Force_min, Force_max, 200)

    f_carga = interp1d(Force_carga_uniq, RESISTENCIA_carga_avg, kind='linear', fill_value='extrapolate')
    f_descarga = interp1d(Force_descarga_uniq, RESISTENCIA_descarga_avg, kind='linear', fill_value='extrapolate')

    RES_carga_interp = f_carga(Force_comun)
    RES_descarga_interp = f_descarga(Force_comun)

    # Histéresis como error relativo medio
    delta_RES = np.abs(RES_carga_interp - RES_descarga_interp)
    denominador = (RES_carga_interp + RES_descarga_interp) / 2
    histeresis_val = np.nanmean(delta_RES / denominador) * 100

    # === PLOTEO ===
    plt.subplot(subplot_idx)
    plt.plot(Force_comun, RES_carga_interp, '-', color=(0, 0.447, 0.741), linewidth=2, label='Carga')
    plt.plot(Force_comun, RES_descarga_interp, '--', color=(0.850, 0.325, 0.098), linewidth=2, label='Descarga')
    plt.xlabel('Fuerza (kN)', fontweight='bold')
    plt.ylabel('Resistencia (Ohm)', fontweight='bold')
    plt.title(f'{base_name}\nHistéresis: {histeresis_val:.2f}%', fontweight='bold')
    plt.legend(loc='best', frameon=True)
    plt.grid(True)
    plt.gca().tick_params(labelsize=10, width=1.5)

    return histeresis_val

plt.rcParams.update({
    "font.size": 16,          # tamaño base
    "axes.titlesize": 18,     # títulos
    "axes.labelsize": 18,     # nombres de ejes
    "xtick.labelsize": 16,    # números en eje X
    "ytick.labelsize": 16,    # números en eje Y
    "legend.fontsize": 18     # leyenda
})
# Iterar sobre cada archivo y graficar

for i, csv_file in enumerate(csv_files):
    # Cargar CSV, saltando la fila de unidades
    df = pd.read_csv(csv_file, skiprows=[1])

    # Convertir a numérico y luego a array de numpy para evitar errores
    #tiempo = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    fuerza = pd.to_numeric(df["Force"], errors='coerce').to_numpy()
    tiempo = pd.to_numeric(df["Time"], errors='coerce').to_numpy()


    # Graficar valores en bruto de la resistencia vs tiempo
    plt.figure(figsize=(10, 6))
    plt.plot(tiempo, resistencia, label=f'Ensayo completo - Velocidad: 0.05mm/s', color=colors[i])
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Resistencia vs Tiempo - Ensayo completo")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
     #Graficar valores en bruto de la resistencia vs fuerza
    plt.figure(figsize=(10, 6))
    plt.plot(fuerza, resistencia, label=f'Ensayo completo - Velocidad: 0.05mm/s', color=colors[i])
    plt.xlabel("Fuerza (kN)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Resistencia vs Fuerza - Ensayo completo")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 6))
    histeresis = calcular_histeresis_carga_descarga(fuerza, resistencia, 111, 'Sensor A')
    plt.tight_layout()
    plt.show()

    max_resistance_index = np.argmax(resistencia)

    # Filtrar los datos para que comiencen desde el valor máximo
    filtered_force = fuerza[max_resistance_index:]
    filtered_resistance = resistencia[max_resistance_index:]

    # Graficar la media de las señales desde el valor máximo
    plt.figure(figsize=(10, 6))
    plt.plot(filtered_force, filtered_resistance, label=f'Ensayo completo filtrado - Velocidad: 0.01mm/s', color='purple')
    plt.xlabel("Fuerza (N)")
    plt.ylabel("Resistencia (Ω)")
    plt.title("Media de Resistencia vs Fuerza (Desde el Máximo)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

#Graficar las tres señales en una única gráfica
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    tiempo = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    plt.plot(tiempo, resistencia, label=f'Medición {i+1}', color=colors[i])

plt.xlabel("Tiempo (s)")
plt.ylabel("Resistencia (kΩ)")
plt.title(f"Resistencia vs Tiempo - Todas las Mediciones")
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
forces = []
resistances = []

for csv_file in csv_files:
    df = pd.read_csv(csv_file, skiprows=[1])
    fuerza = pd.to_numeric(df["Force"], errors='coerce').to_numpy()
    resistencia = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    forces.append(fuerza)
    resistances.append(resistencia)

# Interpolar las señales para alinearlas en un eje común
common_force= np.linspace(min(min(f) for f in forces), max(max(f) for f in forces), 1000)
interpolated_resistances = [np.interp(common_force, f, r) for f, r in zip(forces, resistances)]

# Calcular la media de las resistencias
mean_resistance = np.mean(interpolated_resistances, axis=0)

#Calcular la media de las resistencias sin interpolación - Sería probar y ver cual funciona mejor
# Alinear las señales en el rango común de tiempos
min_length = min(len(f) for f in forces)
trimmed_forces = [f[:min_length] for f in forces]
trimmed_resistances = [r[:min_length] for r in resistances]

# Calcular la media de las resistencias
common_force = np.mean(trimmed_forces, axis=0)
mean_resistance = np.mean(trimmed_resistances, axis=0)


# Graficar la media de las señales
plt.figure(figsize=(10, 6))
plt.plot(common_force, mean_resistance, label="Media de las Mediciones", color='purple')
plt.xlabel("Fuerza (N)")
plt.ylabel("Resistencia (Ω)")
plt.title("Media de Resistencia vs Fuerza")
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

# Transformación log-log de los datos filtrados (para los ensayos de rampa)
log_force = np.log(filtered_common_force)
log_resistance = np.log(filtered_mean_resistance)

# Ajuste lineal sobre los datos transformados
slope, intercept, r_value, _, _ = linregress(log_force, log_resistance)

# Modelo lineal: log(R) = m * log(F) + b
# Entonces: R = exp(b) * F^m

# Graficar datos transformados y recta ajustada
plt.figure(figsize=(10, 6))
plt.scatter(log_force, log_resistance, label="Datos log-log", color='blue')
plt.plot(log_force, slope * log_force + intercept, color='red', label=f'Ajuste lineal\nlog(R)= {slope:.2f}·log(F) + {intercept:.2f}')
plt.xlabel("log(Fuerza)")
plt.ylabel("log(Resistencia)")
plt.title("Linearización log-log de Resistencia vs Fuerza")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Mostrar modelo obtenido
A = np.exp(intercept)
n = -slope
print(f"Modelo aproximado: R ≈ {A:.2f} / F^{n:.2f}")


#Ajuste polinomial de los datos
grado1 = 5
x1=filtered_common_force
y1=filtered_mean_resistance
coeficientes1 = np.polyfit(x1, y1, grado1)

# Crear el polinomio a partir de los coeficientes
polinomio1 = np.poly1d(coeficientes1)

# Generar valores ajustados para el gráfico
x_fit1 = np.linspace(min(x1), max(x1), 100)
y_fit1 = polinomio1(x_fit1)

# Graficar los datos originales y el ajuste polinomial
plt.scatter(x1, y1, color='red', label='Datos originales')
plt.plot(x_fit1, y_fit1, label=f'Ajuste polinomial grado {grado1}\n Coeficientes: {coeficientes1}')
plt.legend()
plt.xlabel('Fuerza (N)')
plt.ylabel('Resistencia (Ω)')
plt.title('Ajuste polinomial')
plt.show()

#Ajuste polinomial de los datos en escala logarítmica
grado2 = 2
x2=log_force
y2=log_resistance
coeficientes2 = np.polyfit(x2, y2, grado2)

# Crear el polinomio a partir de los coeficientes
polinomio2 = np.poly1d(coeficientes2)

# Generar valores ajustados para el gráfico
x_fit2 = np.linspace(min(x2), max(x2), 100)
y_fit2 = polinomio2(x_fit2)

# Graficar los datos originales y el ajuste polinomial
plt.scatter(x2, y2, color='red', label='Datos originales')
plt.plot(x_fit2, y_fit2, label=f'Ajuste polinomial grado {grado2}\n Coeficientes: {coeficientes2}')
plt.legend()
plt.xlabel('log(Fuerza (N))')
plt.ylabel('log(Resistencia (Ω))')
plt.title('Ajuste polinomial en escala logarítmica')
plt.show()
