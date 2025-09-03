#%% VSM Muestras secas - Pablo Tancredi 
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
import os
from sklearn.metrics import r2_score 
from mlognormfit import fit3
from mvshtools import mvshtools as mt
import re
from uncertainties import ufloat
#%%
def lineal(x,m,n):
    return m*x+n

def coercive_field(H, M):
    """
    Devuelve los valores de campo coercitivo (Hc) donde la magnetización M cruza por cero.
    
    Parámetros:
    - H: np.array, campo magnético (en A/m o kA/m)
    - M: np.array, magnetización (en emu/g)
    
    Retorna:
    - hc_values: list de valores Hc (puede haber más de uno si hay múltiples cruces por cero)
    """
    H = np.asarray(H)
    M = np.asarray(M)
    hc_values = []

    for i in range(len(M)-1):
        if M[i]*M[i+1] < 0:  # Cambio de signo indica cruce por cero
            # Interpolación lineal entre (H[i], M[i]) y (H[i+1], M[i+1])
            h1, h2 = H[i], H[i+1]
            m1, m2 = M[i], M[i+1]
            hc = h1 - m1 * (h2 - h1) / (m2 - m1)
            hc_values.append(hc)

    return hc_values
#%% Levanto Archivos
data_capsula = np.loadtxt('patron_PM_agosto25_vacio2.txt', skiprows=12)
data_patron  = np.loadtxt('patron_PM_agosto25.txt', skiprows=12)

#%% Armo vectores
H_cap = data_capsula[:, 0]  # Gauss
m_cap = data_capsula[:, 1]  # emu

H_pat = data_patron[:, 0]  # Gauss
m_pat = data_patron[:, 1]  # emu

fig1, ax = plt.subplots(figsize=(6,4), constrained_layout=True)

ax.plot(H_cap, m_cap, '.-', label='Capsula')
ax.plot(H_pat, m_pat, '.-', label='Patron')

for a in [ax]:
    a.legend(ncol=1)
    a.grid()
    a.set_ylabel('m (emu)')
plt.xlabel('H (G)')
plt.show()

#%% Masas y volumen 
masa_capsula_vacia=1.17461 #g 
masa_Dy2O3 = 0.37430 #g 

print(f'masa patron Dy2O3 = {masa_Dy2O3:.5f} g')

vol_Dy2O3 = 0.16308 # cm³ 
print(f'volumen Dy2O3 = {vol_Dy2O3:.5f} cm3')

densidad_Dy2O3 = masa_Dy2O3/vol_Dy2O3 #g/cm3
print(f'densidad Dy2O3 = {densidad_Dy2O3:.5f} g/cm3')

#%% Ajustes lineales

(pendiente,ordenada),((var_pendiente,_),(_,var_ordenada))= curve_fit(lineal,H_pat,m_pat)
pendiente_CGS=ufloat(pendiente,np.sqrt(var_pendiente))# emu/G
ordenada_CGS=ufloat(ordenada,np.sqrt(var_ordenada)) # emu

x_aux=np.linspace(-19e3,19e3,1000)
y_aux=lineal(x_aux,pendiente.n,ordenada.n)

texto=f'm={pendiente<_CGS:.4eS} emu/G\nn={ordenada_CGS:.4eS} emu/g'

fig1, ax = plt.subplots(figsize=(6,4), constrained_layout=True)
ax.plot(H_pat, m_pat, 'o-', label='Patron')
ax.plot(x_aux, y_aux, '-', label='AL')
 
for a in [ax]:
    a.legend(ncol=1)
    a.grid()
    a.set_ylabel('m (emu/g)')
ax.text(0.55, 0.25, texto, transform=ax.transAxes, 
        fontsize=10, va='center',ha='left', 
        bbox=dict(boxstyle="round", ec="0.5", alpha=0.8))
        
plt.xlabel('H (G)')
plt.show()
#%%
pendiente_vol_CGS=pendiente_CGS/vol_Dy2O3 #emu/cm3/G




x_m=pendiente
x_cgs= x_m*densidad_Dy2O3
x_vol_SI=4*np.pi*x_cgs*1e-3

print(f"χ vol (SI) = {x_vol_SI:.3eS}")

'''Procedimiento Paso a Paso
1. Calcular la Pendiente Bruta (pendiente_bruta)
Ajusta tus datos (señal emu vs campo Gauss) a una recta M_senal = pendiente_bruta * H_campo + offset.
La unidad de pendiente_bruta es [emu / G].

2. Convertir la Pendiente a una Base Volumétrica (pendiente_vol_cgs)
Normaliza la señal por el volumen de tu muestra. Esto te da la magnetización en unidades CGS.
pendiente_vol_cgs = pendiente_bruta [emu/G] / volumen [cm³]

La unidad de pendiente_vol_cgs es [emu / (cm³ · G)].
Nota: emu/cm³ es la unidad CGS de magnetización (M).

3. Conversión de Unidades CGS a SI
Este es el paso crucial. Necesitamos un factor de conversión que transforme [emu / (cm³ · G)] en [adimensional] en el SI.

Las equivalencias necesarias son:

1 emu = 10⁻³ A·m² (momento magnético)

1 G (Gauss) = 10⁻⁴ T (Tesla) (inducción magnética)

1 T = 1 N / (A·m) (definición de Tesla)

La relación entre H (A/m) y B (T) en el vacío es: B = μ₀H, donde μ₀ = 4π × 10⁻7 N/A².

Derivación del Factor de Conversión:
Queremos convertir la pendiente dM/dH.

dM (CGS: emu/cm³) a dM (SI: A/m):
1 emu/cm³ = (10⁻³ A·m²) / (10⁻⁶ m³) = 10³ A/m
*(Porque 1 cm³ = 10⁻⁶ m³)*

dH (CGS: G) a dH (SI: A/m):
Primero, convertimos Gauss a Tesla: 1 G = 10⁻⁴ T.
Luego, usamos H = B / μ₀:
dH [A/m] = (dH [T]) / μ₀ = (dH [G] × 10⁻⁴) / (4π × 10⁻7)
dH [A/m] = dH [G] × 10⁻⁴ / (4π × 10⁻7) = dH [G] × (1000 / (4π))
dH [A/m] = dH [G] × (1 / (4π × 10⁻³))

Ahora, juntamos todo para la pendiente dM/dH:
(dM/dH)_SI = (dM_cgs [emu/cm³/G] × 10³ A/m) / (dH_cgs [G] / (4π × 10⁻³) A/m/G)
(dM/dH)_SI = dM_cgs/dH_cgs × 10³ × (4π × 10⁻³)
(dM/dH)_SI = dM_cgs/dH_cgs × 4π

¡Resultado sorprendente! El factor de conversión es 4π. La densidad y la masa no aparecen directamente porque ya usaste el volumen en el paso 2.

4. Fórmula Final
La susceptibilidad volumétrica adimensional en el SI (χ_vol) se calcula directamente como:

χ_vol = 4π × pendiente_vol_cgs

χ_vol = 4π × (pendiente_bruta [emu/G] / volumen [cm³])

Resumen en una Celda de Código Python
python
import numpy as np
from uncertainties import ufloat

# --- TUS DATOS EXPERIMENTALES ---
pendiente_bruta = ufloat(1.23e-3, 2e-5)  # Ejemplo: pendiente M vs H en [emu/G]
volumen = ufloat(0.005, 0.0001)          # Ejemplo: volumen de la muestra en [cm³]

# --- CÁLCULO ---
# 1. Calcular la pendiente volumétrica en CGS
pendiente_vol_cgs = pendiente_bruta / volumen  # Unidad: [emu/(cm³·G)]

# 2. Convertir a susceptibilidad volumétrica en SI (adimensional)
chi_vol_si = 4 * np.pi * pendiente_vol_cgs

# --- IMPRESIÓN DE RESULTADOS ---
print("--- Resultados ---")
print(f"Pendiente bruta (emu/G) = {pendiente_bruta:.3eS}")
print(f"Volumen (cm³) = {volumen:.3eS}")
print(f"Pendiente vol. CGS (emu/(cm³·G)) = {pendiente_vol_cgs:.3eS}")
print(f"χ_vol (SI, adimensional) = {chi_vol_si:.3eS}") # Usa 'S' para error entre paréntesis
Ejemplo Numérico
Pendiente Bruta: 1.00 × 10⁻³ emu/G

Volumen de la muestra: 0.010 cm³

pendiente_vol_cgs = (1.00e-3 emu/G) / (0.010 cm³) = 0.100 emu/(cm³·G)

χ_vol_si = 4 * π * 0.100 ≈ 1.2566

Resultado: La susceptibilidad volumétrica es aproximadamente 1.26 (adimensional). Este sería un valor típico para un material paramagnético fuerte o ferromagnético cerca de la saturación.

Este método es muy robusto porque utiliza el volumen medido directamente, evitando tener que usar la densidad como cantidad intermedia.


'''





# %%
