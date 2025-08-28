import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.interpolate import interp1d

csv_files = ["Ciclico/0.001mm-s/FSR_Ciclico_0.001_NoAmo.csv", "Ciclico/0.001mm-s/FSR_Ciclico_0.001_100Infill.csv"]
#["Ciclico/0.01mm-s/N3_Prueba_Cíclico_50_0.01mms.csv", "Ciclico/0.01mm-s/N3_Prueba_Cíclico_100_0.01mms.csv", "Ciclico/0.01mm-s/Cíclico_500_0.01mms.csv"]
#["Ciclico/0.01mm-s/N3_Prueba_Cíclico_50_0.01mms.csv"]
colors = ['blue', 'green', 'red', 'purple', 'orange']

def calcular_histeresis_carga_descarga(tension, strain, subplot_idx, base_name):
    tension = np.array(tension)
    strain = np.array(strain)

    # Eliminar NaNs
    valid_idx = ~np.isnan(tension) & ~np.isnan(strain)
    tension = tension[valid_idx]
    strain = strain[valid_idx]

    if len(tension) < 3:
        return np.nan

    # Índice del pico
    peak_idx = np.argmax(tension)

    # Separar carga y descarga
    tension_carga = tension[:peak_idx+1]
    strain_carga = strain[:peak_idx+1]
    tension_descarga = tension[peak_idx:]
    strain_descarga = strain[peak_idx:]

    # Agrupar valores duplicados con promedio
    def agrupar_promedio(x, y):
        x_unique, inverse_idx = np.unique(x, return_inverse=True)
        y_avg = np.zeros_like(x_unique, dtype=float)
        for i in range(len(x_unique)):
            y_avg[i] = np.mean(y[inverse_idx == i])
        return x_unique, y_avg

    tension_carga_uniq, strain_carga_avg = agrupar_promedio(tension_carga, strain_carga)
    tension_descarga_uniq, strain_descarga_avg = agrupar_promedio(tension_descarga, strain_descarga)

    # Interpolación sobre rango común
    tension_min = max(np.min(tension_carga_uniq), np.min(tension_descarga_uniq))
    tension_max = min(np.max(tension_carga_uniq), np.max(tension_descarga_uniq))

    if tension_max <= tension_min:
        return np.nan

    tension_comun = np.linspace(tension_min, tension_max, 200)

    f_carga = interp1d(tension_carga_uniq, strain_carga_avg, kind='linear', fill_value='extrapolate')
    f_descarga = interp1d(tension_descarga_uniq, strain_descarga_avg, kind='linear', fill_value='extrapolate')

    RES_carga_interp = f_carga(tension_comun)
    RES_descarga_interp = f_descarga(tension_comun)

    # Histéresis como error relativo medio
    delta_RES = np.abs(RES_carga_interp - RES_descarga_interp)
    denominador = (RES_carga_interp + RES_descarga_interp) / 2
    histeresis_val = np.nanmean(delta_RES / denominador) * 100

    # === PLOTEO ===
    plt.subplot(subplot_idx)
    plt.plot(tension_comun, RES_carga_interp, '-', color=(0, 0.447, 0.741), linewidth=2, label='Carga')
    plt.plot(tension_comun, RES_descarga_interp, '--', color=(0.850, 0.325, 0.098), linewidth=2, label='Descarga')
    plt.xlabel('Fuerza (kN)', fontweight='bold')
    plt.ylabel('Resistencia (Ω)', fontweight='bold')
    plt.title(f'{base_name}\nHistéresis: {histeresis_val:.2f}%', fontweight='bold')
    plt.legend(loc='best', frameon=True)
    plt.grid(True)
    plt.gca().tick_params(labelsize=10, width=1.5)

    return histeresis_val

def calcular_modulo_young_auto(strain, stress, ventana=50):
    strain = np.array(strain)
    stress = np.array(stress)

    # Eliminar NaNs
    mask_valid = ~np.isnan(strain) & ~np.isnan(stress)
    strain = strain[mask_valid]
    stress = stress[mask_valid]

    mejor_r2 = -np.inf
    mejor_slope = np.nan
    mejor_intercept = np.nan
    mejor_strain = None
    mejor_stress = None

    for i in range(len(strain) - ventana):
        x = strain[i:i+ventana]
        y = stress[i:i+ventana]

        if np.ptp(x) < 1e-4:  # evitar ventanas sin variación
            continue

        slope, intercept, r_value, _, _ = linregress(x, y)
        if r_value**2 > mejor_r2:
            mejor_r2 = r_value**2
            mejor_slope = slope
            mejor_intercept = intercept
            mejor_strain = x
            mejor_stress = y

    return mejor_slope, mejor_intercept, mejor_strain, mejor_stress, mejor_r2

plt.rcParams.update({
    "font.size": 14,          # tamaño base
    "axes.titlesize": 16,     # títulos
    "axes.labelsize": 16,     # nombres de ejes
    "xtick.labelsize": 14,    # números en eje X
    "ytick.labelsize": 14,    # números en eje Y
    "legend.fontsize": 14     # leyenda
})

# Graficar cada archivo individualmente
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    time = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistance = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    force = pd.to_numeric(df["Force"], errors='coerce').to_numpy()


    plt.figure(figsize=(10, 6))
    plt.plot(time, resistance, label=f'Gráfico del sensor FlexiForce a velocidad: 0,005 mm/s ', color=colors[1])
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Ensayo cíclico Resistencia vs Tiempo ")
    plt.grid(True)

    plt.figure(figsize=(10, 6))
    plt.plot(force, resistance, label=f'Gráfico del sensor FlexiForce a velocidad: 0,05 mm/s ', color=colors[1])
    plt.xlabel("Fuerza (kN)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Ensayo cíclico Resistencia vs Fuerza  ")
    plt.grid(True)

    plt.figure(figsize=(10, 6))
    subplot_idx = 111  # 1 fila, 1 columna, posición 1
    histeresis_val = calcular_histeresis_carga_descarga(force, resistance, subplot_idx, f'Gráfica de histéresis')
    plt.tight_layout()
    plt.show()

# Comparación de todas las curvas respecto al tiempo
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    time = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    resistance = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    force = pd.to_numeric(df["Force"], errors='coerce').to_numpy()


    plt.figure(figsize=(10, 6))
    plt.plot(time, resistance, label=f'Gráficode todas las muestras del sensor FSR a velocidad: 0,001 mm/s ', color=colors[1])
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Ensayo cíclico Resistencia vs Tiempo ")
    plt.grid(True)

    plt.figure(figsize=(10, 6))
    plt.plot(force, resistance, label=f'Gráfico de todas las muestras del sensor FSR a velocidad: 0,001 mm/s', color=colors[1])
    plt.xlabel("Fuerza (N)")
    plt.ylabel("Resistencia (Ω)")
    plt.title(f"Resistencia vs Fuerza")
    plt.grid(True)

# Comparación de todas las curvas respecto a la fuerza
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    resistance = pd.to_numeric(df["RESISTENCIA"], errors='coerce').to_numpy()
    force = pd.to_numeric(df["Force"], errors='coerce').to_numpy()

    plt.plot(force, resistance, label=f'Medición {i+1}', color=colors[i])

plt.xlabel("Fuerza (kN)")
plt.ylabel("Resistencia (Ω)")
plt.title("Resistencia vs Fuerza - Todas las Mediciones")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()