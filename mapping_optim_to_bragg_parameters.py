# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 11:40:29 2024

@author: schreibj
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Define the file path
# file_path = r"Z:\Data\Jan\Lab\Mastertabel_FP_cavity_measurements_20220927_LIGENTEC_W2F6D8 with chirp estims left and right- Cleaned_100724.CSV"
file_path = r"C:\Users\schreibj\Desktop\Local version 071024\Mastertabel_FP_cavity_measurements_20220927_LIGENTEC_W2F6D8 with chirp estims left and right- Cleaned_100724.CSV"
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
# output_path = rf'Z:\Data\Jan\Lab\pairplot_{timestamp}.png'  
output_path = rf"C:\Users\schreibj\Desktop\Local version 071024\pairplot_{timestamp}.png"


# Load the data into a DataFrame
data = pd.read_csv(file_path, sep=';', decimal=',')

# Extract columns into separate variables
device_number = data['Device #']
w0_um = data['W0 (um)']
dw_um = data['DW (um)']
p_um = data['P (um)']
f_0_thz = data['f_0 (THz)']
d_1_2pi_ghz = data['D_1/2pi (GHz)']
kappa_m_inv = data['Kappa (m^-1)']
strength_estimation_redside = data['Redside - % res. width chirp']
strength_estimation_blueside = data['Blueside - % res. width chirp']

# (Optional) Print to check
print(device_number)
print(w0_um)
print(dw_um)
print(p_um)
print(f_0_thz)
print(d_1_2pi_ghz)
print(kappa_m_inv)
print(strength_estimation_redside)
print(strength_estimation_blueside)

# Plotting
# plt.figure(figsize=(10, 6))
# plt.plot(f_0_thz, w0_um, marker='o', linestyle='', color='b')
# plt.title('w0 (um) over f_0 (THz)')
# plt.xlabel('f_0 (THz)')
# plt.ylabel('w0 (um)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.plot(f_0_thz, dw_um, marker='o', linestyle='', color='b')
# plt.title('dw (um) over f_0 (THz)')
# plt.xlabel('f_0 (THz)')
# plt.ylabel('dw (um)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.plot(f_0_thz, p_um, marker='o', linestyle='', color='b')
# plt.title('P (um) over f_0 (THz)')
# plt.xlabel('f_0 (THz)')
# plt.ylabel('P (um)')
# plt.grid()
# plt.show()


# plt.figure(figsize=(10, 6))
# plt.plot(d_1_2pi_ghz, w0_um, marker='o', linestyle='', color='b')
# plt.title('w0 (um) over D_1/2pi (GHz)')
# plt.xlabel('D_1/2pi (GHz)')
# plt.ylabel('w0 (um)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.plot(d_1_2pi_ghz, dw_um, marker='o', linestyle='', color='b')
# plt.title('dw (um) over D_1/2pi (GHz)')
# plt.xlabel('D_1/2pi (GHz)')
# plt.ylabel('dw (um)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.plot(d_1_2pi_ghz, p_um, marker='o', linestyle='', color='b')
# plt.title('P (um) over D_1/2pi (GHz)')
# plt.xlabel('D_1/2pi (GHz)')
# plt.ylabel('P (um)')
# plt.grid()
# plt.show()


# plt.figure(figsize=(10, 6))
# plt.plot(kappa_m_inv, w0_um, marker='o', linestyle='', color='b')
# plt.title('w0 (um) over Kappa (m^-1)')
# plt.xlabel('Kappa (m^-1)')
# plt.ylabel('w0 (um)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.plot(kappa_m_inv, dw_um, marker='o', linestyle='', color='b')
# plt.title('dw (um) over Kappa (m^-1)')
# plt.xlabel('Kappa (m^-1)')
# plt.ylabel('dw (um)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.plot(kappa_m_inv, p_um, marker='o', linestyle='', color='b')
# plt.title('P (um) over Kappa (m^-1)')
# plt.xlabel('Kappa (m^-1)')
# plt.ylabel('P (um)')
# plt.grid()
# plt.show()


#Plotting with seaborn

sns.pairplot(data=pd.read_csv(file_path, sep=';', decimal=','), hue="Redside - % res. width chirp")
plt.savefig(output_path, dpi=300, bbox_inches='tight')  # Specify dpi for high resolution




sns.set_theme(style="whitegrid")

# Load the example planets dataset
planets = sns.load_dataset("planets")

cmap = sns.cubehelix_palette(rot=-.2, as_cmap=True)
g = sns.relplot(
    data=data,
    x="Kappa (m^-1)", y="DW (um)",
    hue="W0 (um)", size="P (um)",
    palette=cmap, sizes=(10, 200) ) 

# g.set(xscale="log", yscale="log")
# g.ax.xaxis.grid(True, "minor", linewidth=.25)
# g.ax.yaxis.grid(True, "minor", linewidth=.25)
# g.despine(left=True, bottom=True)


sns.set_theme(style="whitegrid")

# Load the example planets dataset
planets = sns.load_dataset("planets")

cmap = sns.cubehelix_palette(rot=-.2, as_cmap=True)
g = sns.relplot(
    data=data,
    x="Kappa (m^-1)", y="DW (um)",
    hue="W0 (um)", size="Redside - % res. width chirp",
    palette=cmap, sizes=(10, 200) ) 

plt.savefig(output_path, dpi=300, bbox_inches='tight')

