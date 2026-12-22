import numpy as np

def tx_state_space(t, x, vs_abc_func, omega_g, tipo_carga, P_carga, fp, params):
    """
    Espacio de estados para transformador trifásico con carga dinámica.
    Estados x (9 variables):
    [λ_a, λ_b, λ_c, i_sa, i_sb, i_sc, vc_a, vc_b, vc_c]
    """
    # Desempaquetar estados
    flujo = x[0:3]
    i_sec = x[3:6]
    v_cap = x[6:9]
    
    # 1. Tensiones de entrada trifásicas
    v_prim = np.array(vs_abc_func(t)) 
    
    # 2. Corriente de Magnetización (Saturación no lineal escalada a los kVA)
    V_fase_peak = (params['Vn'] / np.sqrt(3)) * np.sqrt(2)
    flujo_nom = V_fase_peak / omega_g if omega_g > 0 else 1.0
    
    # Estimar una corriente de magnetización base (aprox 2% de la carga nominal)
    S_carga = P_carga * 1000 if P_carga > 0 else 1000
    I_base = S_carga / (np.sqrt(3) * params['Vn'])
    I_mag_nom = I_base * 0.02 
    if I_mag_nom < 1e-3: I_mag_nom = 1.0
    
    # Modelo polinómico de saturación
    flujo_pu = flujo / flujo_nom
    i_mag = I_mag_nom * (flujo_pu + 0.05 * (flujo_pu ** 7))
    
    # 3. Parámetros de la Carga (reflejada al primario)
    S_fase = S_carga / 3
    Z_mag = ((params['Vn'] / np.sqrt(3)) ** 2) / S_fase
    
    R_L = Z_mag * fp
    X_L = Z_mag * np.sin(np.arccos(fp))
    
    # Reactancia de fuga parásita (1% de la resistencia) para evitar rigidez numérica extrema
    L_L = (R_L * 0.01) / omega_g if omega_g > 0 else 1e-3
    C_L = 1.0  # Cortocircuito capacitivo por defecto
    
    if "Inductiva" in tipo_carga:
        L_L = X_L / omega_g if X_L > 0 else 1e-3
    elif "Capacitiva" in tipo_carga:
        C_L = 1 / (omega_g * X_L) if X_L > 0 else 1.0
        
    # 4. Ecuaciones Diferenciales
    R_prim = 0.5 # Resistencia del devanado primario
    
    # Corriente total absorbida de la red (Magnetización + Carga)
    i_prim = i_mag + i_sec
    
    # dλ/dt = V_prim - R_prim * I_prim
    dflujo = v_prim - R_prim * i_prim
    
    # di_sec/dt = (V_sec_inducida - R_L*i_sec - v_cap) / L_L
    di_sec = (dflujo - R_L * i_sec - v_cap) / L_L
    
    # dv_cap/dt = i_sec / C_L
    if "Capacitiva" in tipo_carga:
        dv_cap = i_sec / C_L
    else:
        dv_cap = np.zeros(3)
        
    return np.concatenate([dflujo, di_sec, dv_cap])

def tx_out(t, x_s, vs_abc_handle):
    """
    Procesamiento de resultados. 
    Extrae la Fase A para compatibilidad directa con las gráficas 1D de la interfaz.
    """
    # Extraemos los estados solo de la fase A (índices 0, 3, 6)
    flujo_a = x_s[:, 0]
    
    n_pts = len(t)
    v_prim_a = np.zeros(n_pts)
    
    for i in range(n_pts):
        v_prim_a[i] = vs_abc_handle(t[i])[0]
        
    # Tensión secundaria inducida (e = dλ/dt aproximada numéricamente)
    v_sec_inducida = np.gradient(flujo_a, t)
    
    # Reconstrucción de la corriente primaria total real basándonos en la caída de tensión
    R_prim = 0.5
    i_prim_a = (v_prim_a - v_sec_inducida) / R_prim
    
    return v_prim_a, v_sec_inducida, i_prim_a, flujo_a