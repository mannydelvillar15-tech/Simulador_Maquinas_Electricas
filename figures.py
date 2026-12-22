# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 15:59:02 2026

@author: matas
"""

import pandas as pd
import numpy as np
import re

# 1. Cargar el archivo CSV
archivo = 'Inertia_H15_noExtLoops.csv'
df = pd.read_csv(archivo)

# Diccionario temporal para agrupar las columnas que pertenecen a la misma variable
grupos_columnas = {}

# 2. Analizar y agrupar los nombres de las columnas
for col in df.columns:
    if col == 'time':
        grupos_columnas['time'] = [col]
        continue
        
    # Buscar el patrón "_values" o "_values_X" al final del nombre
    match = re.match(r'(.*)_values(?:_(\d+))?$', col)
    
    if match:
        nombre_base = match.group(1) # Extrae la parte antes de _values
        
        if nombre_base not in grupos_columnas:
            grupos_columnas[nombre_base] = []
            
        grupos_columnas[nombre_base].append(col)
    else:
        # Si hay alguna columna que no siga el patrón, la guarda tal cual
        grupos_columnas[col] = [col]

# 3. Extraer los datos y crear las variables dinámicamente
print("Variables extraídas y creadas en el espacio de trabajo:")

for nombre_variable, columnas in grupos_columnas.items():
    if nombre_variable == 'time':
        # Guardar el tiempo como un array 1D
        datos = df['time'].to_numpy()
    else:
        # Ordenar las columnas para asegurar que _1, _2, _3 queden en el orden correcto
        # Extrae el número del final para ordenar matemáticamente, no alfabéticamente
        columnas.sort(key=lambda x: int(re.search(r'_(\d+)$', x).group(1)) if re.search(r'_(\d+)$', x) else 0)
        
        # Extraer los datos como una matriz NumPy
        datos = df[columnas].to_numpy()
        
        # Si es una sola columna, aplanarla a un vector 1D (opcional pero más cómodo)
        if datos.shape[1] == 1:
            datos = datos.flatten()
            
    # Asignar la matriz a una variable global con el nombre limpio
    globals()[nombre_variable] = datos
    
    # Imprimir un resumen de lo que se ha creado
    print(f" -> {nombre_variable}: matriz de tamaño {datos.shape}")

print("\n¡Importación completada con éxito!")