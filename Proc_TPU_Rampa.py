import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.interpolate import interp1d

csv_files = ["CT_1.csv", "CT_2.csv", "CT_3.csv", "CT_4.csv", "CT_5.csv"]
#["mean_TPU_82A_0º.csv", "mean_TPU_82A_45º.csv", "mean_TPU_82A_90º.csv", "mean_TPU_82A_Concentric.csv"]
#["Dedo_40__Giroide_1.csv"]
#csv_files = 
colors = ['blue', 'green', 'red', 'purple', 'orange']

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
    strain = pd.to_numeric(df["Displacement"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Force"], errors='coerce').to_numpy()

    # Calcular módulo de Young automáticamente
    young, intercept, strain_lin, stress_lin, r2 = calcular_modulo_young_auto(strain, stress)

    plt.figure(figsize=(10, 6))
    plt.plot(strain, stress, label=f'Probeta tipo dedo', color=colors[i])
    plt.xlabel("Deformación (%)")
    plt.ylabel("Tensión (MPa)")
    plt.title(f"Probeta tipo dedo hasta rotura | Módulo de Young ≈ {young:.3f} MPa | R² ≈ {r2:.4f}")
    plt.grid(True)

    if strain_lin is not None:
        ajuste = young * strain_lin + intercept
        plt.fill_between(strain_lin, stress_lin, color='orange', alpha=0.2, label="Zona lineal")
        plt.plot(strain_lin, ajuste, '--', color='black', label="Ajuste lineal")

    plt.legend()
    plt.tight_layout()
    plt.show()

# Comparación de todas las curvas
plt.figure(figsize=(10, 6))
for i, csv_file in enumerate(csv_files):
    df = pd.read_csv(csv_file, skiprows=[1])
    strain = pd.to_numeric(df["Tensile strain (Displacement)"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Tensile stress"], errors='coerce').to_numpy()
    plt.plot(strain, stress, label=f'Muestra {i+1}', color=colors[i])

plt.xlabel("Deformación (%)")
plt.ylabel("Tensión (MPa)")
plt.title("Tensión vs Deformación - Configuración Concéntrica")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Promedio
strains = []
stresses = []

for csv_file in csv_files:
    df = pd.read_csv(csv_file, skiprows=[1])
    strain = pd.to_numeric(df["Tensile strain (Displacement)"], errors='coerce').to_numpy()
    stress = pd.to_numeric(df["Tensile stress"], errors='coerce').to_numpy()
    strains.append(strain)
    stresses.append(stress)

common_strain = np.linspace(min(min(f) for f in strains), max(max(f) for f in strains), 1000)
interpolated_stresses = [np.interp(common_strain, f, r) for f, r in zip(strains, stresses)]
mean_stresses = np.mean(interpolated_stresses, axis=0)

# Módulo Young medio
young_prom, intercept_prom, strain_lin_prom, stress_lin_prom, r2_prom = calcular_modulo_young_auto(common_strain, mean_stresses)

plt.figure(figsize=(10, 6))
plt.plot(common_strain, mean_stresses, label="Media de la Configuración Concéntrica", color='purple')
plt.xlabel("Deformación (%)")
plt.ylabel("Tensión (MPa)")
plt.title(f"Media Tensión vs Deformación\nMódulo de Young ≈ {young_prom:.3f} MPa | R² ≈ {r2_prom:.4f}")
plt.grid(True)

if strain_lin_prom is not None:
    ajuste_prom = young_prom * strain_lin_prom + intercept_prom
    plt.fill_between(strain_lin_prom, stress_lin_prom, alpha=0.2, color='orange', label="Zona lineal")
    plt.plot(strain_lin_prom, ajuste_prom, '--', color='black', label="Ajuste lineal")

plt.legend()
plt.tight_layout()
plt.show()