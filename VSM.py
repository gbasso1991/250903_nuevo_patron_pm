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





# %%
