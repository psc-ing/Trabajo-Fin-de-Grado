import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from scipy.stats import iqr

csv_files = ["TENSION.CICLICO.DOGBONE_30.csv", "TENSION.CICLICO.DOGBONE_40.csv", "TENSION.CICLICO.DOGBONE_50.csv", "TENSION.CICLICO.DOGBONE_60.csv", "TENSION.CICLICO.DOGBONE_70.csv"]
colors = ['blue', 'green', 'red', 'purple', 'orange']


def calcular_histeresis_carga_descarga(tension, strain, subplot_idx, base_name):
    tension = np.array(tension)
    strain = np.array(strain)

    # --- Eliminar NaNs ---
    valid_idx = ~np.isnan(tension) & ~np.isnan(strain)
    tension = tension[valid_idx]
    strain = strain[valid_idx]
    if len(tension) < 3:
        return np.nan

    # --- Índice del pico máximo ---
    peak_idx = np.argmax(tension)

    # --- Separar carga y descarga ---
    strain_carga = strain[:peak_idx+1]
    tension_carga = tension[:peak_idx+1]
    strain_descarga = strain[peak_idx:]
    tension_descarga = tension[peak_idx:]

    # --- Ordenar por deformación ---
    orden_carga = np.argsort(strain_carga)
    orden_descarga = np.argsort(strain_descarga)
    strain_carga = strain_carga[orden_carga]
    tension_carga = tension_carga[orden_carga]
    strain_descarga = strain_descarga[orden_descarga]
    tension_descarga = tension_descarga[orden_descarga]

    # --- Interpolación sobre rango común de deformación ---
    strain_min = max(np.min(strain_carga), np.min(strain_descarga))
    strain_max = min(np.max(strain_carga), np.max(strain_descarga))
    if strain_max <= strain_min:
        return np.nan

    strain_comun = np.linspace(strain_min, strain_max, 500)
    f_carga = interp1d(strain_carga, tension_carga, kind='linear', fill_value='extrapolate')
    f_descarga = interp1d(strain_descarga, tension_descarga, kind='linear', fill_value='extrapolate')

    tension_carga_interp = f_carga(strain_comun)
    tension_descarga_interp = f_descarga(strain_comun)

    # --- Calcular áreas por integración (trapecios) ---
    area_carga = np.trapz(tension_carga_interp, strain_comun)
    area_descarga = np.trapz(tension_descarga_interp, strain_comun)

    # --- Histéresis relativa al área de carga ---
    histeresis_val = ((area_carga - area_descarga) / area_carga) * 100 if area_carga != 0 else np.nan

    # === PLOTEO ===
    plt.subplot(subplot_idx)
    plt.plot(strain_comun, tension_carga_interp, '-', color='blue', linewidth=2, label='Carga')
    plt.plot(strain_comun, tension_descarga_interp, '--', color='red', linewidth=2, label='Descarga')
    plt.xlabel('Deformación (%)', fontweight='bold')
    plt.ylabel('Tensión (MPa)', fontweight='bold')
    plt.title(f'{base_name}\nHistéresis (área): {histeresis_val:.2f}%', fontweight='bold')
    plt.legend(loc='best', frameon=True)
    plt.grid(True)
    plt.gca().tick_params(labelsize=10, width=1.5)

    return histeresis_val


def calcular_modulo_young_auto(strain, stress, ventana=8):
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
    "font.size": 16,          # tamaño base
    "axes.titlesize": 18,     # títulos
    "axes.labelsize": 18,     # nombres de ejes
    "xtick.labelsize": 16,    # números en eje X
    "ytick.labelsize": 16,    # números en eje Y
    "legend.fontsize": 16     # leyenda
})


# Graficar cada archivo individualmente
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    time = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Tensile stress"], errors='coerce').to_numpy()
    strain = pd.to_numeric(df["Tensile strain (Displacement)"], errors='coerce').to_numpy()
    
    
    plt.figure(figsize=(10, 6))
    plt.plot(time, stress, label=f'Gráfico {i+1} - Porcentaje de relleno: {(i+1)*10+20}', color=colors[i])
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Tensión (MPa)")
    plt.title(f"Ensayo cíclico tensión {(i+1)*10+20}%")
    plt.grid(True)
    
#     media_tension = df.groupby("Tensile strain (Displacement)")["Tensile stress"].mean().reset_index()

     # Calcular módulo de Young automáticamente
    young, intercept, strain_lin, stress_lin, r2 = calcular_modulo_young_auto(strain, stress)

    plt.figure(figsize=(10, 6))
    plt.plot(strain, stress, label=f'Gráfico {i+1} - Porcentaje de relleno: {(i+1)*10+20}', color=colors[i])
    plt.xlabel("Deformación (%)")
    plt.ylabel("Tensión (MPa)")
    plt.title(f"Tensión vs Tiempo {i+1}| Módulo de Young ≈ {young:.3f} N/mm² | R² ≈ {r2:.4f}")
    plt.grid(True)

    if strain_lin is not None:
        ajuste = young * strain_lin + intercept
        plt.fill_between(strain_lin, stress_lin, color='orange', alpha=0.2, label="Zona lineal")
        plt.plot(strain_lin, ajuste, '--', color='black', label="Ajuste lineal")

    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    subplot_idx = 111  # 1 fila, 1 columna, posición 1
    histeresis_val = calcular_histeresis_carga_descarga(stress, strain, subplot_idx, f'{(i+1)*10+20}% relleno')
    plt.tight_layout()
    plt.show()
    
# Comparación de todas las curvas respecto al tiempo
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    time = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Tensile stress"], errors='coerce').to_numpy()
    plt.plot(time, stress, label=f'Porcentaje de relleno: {(i+1)*10+20}', color=colors[i])

plt.xlabel("Tiempo (s)")
plt.ylabel("Tensión (MPa)")
plt.title("Tensión vs Tiempo - Todas las Mediciones")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Comparación de todas las curvas respecto a la deformación
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    strain = pd.to_numeric(df["Tensile strain (Displacement)"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Tensile stress"], errors='coerce').to_numpy()
    plt.plot(strain, stress, label=f'Porcentaje de relleno: {(i+1)*10+20}', color=colors[i])

plt.xlabel("Deformación (%)")
plt.ylabel("Tensión (MPa)")
plt.title("Tensión vs Deformación - Todas las Mediciones")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# Listas para almacenar las curvas interpoladas de los picos
interpolated_peaks_curves = []
interpolated_times = []

# Recorre cada archivo y genera la curva interpolada a partir de los picos
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    time = pd.to_numeric(df["Time"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Tensile stress"], errors='coerce').to_numpy()

    # Eliminar valores inválidos
    valid_mask = ~np.isnan(time) & ~np.isnan(stress)
    time = time[valid_mask]
    stress = stress[valid_mask]

    # Estimar prominencia usando el rango intercuartílico
    prom = 0.5 * iqr(stress)
    peaks, _ = find_peaks(stress, prominence=prom)

    time_peaks = time[peaks]
    stress_peaks = stress[peaks]

    if len(time_peaks) >= 2:
        interp_func = interp1d(time_peaks, stress_peaks, kind='cubic', fill_value="extrapolate")
        time_interp = np.linspace(time_peaks[0], time_peaks[-1], 500)
        stress_interp = interp_func(time_interp)

        interpolated_times.append(time_interp)
        interpolated_peaks_curves.append(stress_interp)

# Crear un eje de tiempo común para todas las curvas
if interpolated_times:
    min_time = max(t[0] for t in interpolated_times)
    max_time = min(t[-1] for t in interpolated_times)
    common_time = np.linspace(min_time, max_time, 500)

    # Interpolar todas las curvas a ese eje de tiempo común
    aligned_peaks_curves = [
        np.interp(common_time, t, s) for t, s in zip(interpolated_times, interpolated_peaks_curves)
    ]
    mean_peaks_curve = np.mean(aligned_peaks_curves, axis=0)

    # Graficar todas las curvas individuales más la media
    plt.figure(figsize=(10, 6))
    for i, curve in enumerate(aligned_peaks_curves):
        plt.plot(common_time, curve, alpha=0.5, label=f"Porcentaje de relleno: {(i+1)*10+20}")
    plt.plot(common_time, mean_peaks_curve, color='black', linewidth=2.5, label="Media de máximos")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Tensión (MPa)")
    plt.title("Interpolación de los Máximos de Tensión vs Tiempo")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
else:
    print("No se detectaron suficientes picos para interpolar.")
