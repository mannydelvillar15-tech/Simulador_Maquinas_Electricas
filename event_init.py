import numpy as np

def get_scenarios(voltage_type, torque_type, params):
    """
    Genera las funciones (handles) de tensión y par según la selección de Streamlit.
    """
    
    # Extraemos parámetros comunes (con valores de seguridad por si acaso)
    t_ini = params.get('t_ini', 0.5)
    omega_g = params.get('omega_g', 2 * np.pi * 50)
    duracion = params.get('duracion', 0.5)
    
    # Constante de transformación para conservar potencia
    K = np.sqrt(2/3)

    # ---------------------------------------------------------
    # 1. GENERADOR DE FUNCIÓN DE TENSIÓN (vs_abc)
    # ---------------------------------------------------------
    if voltage_type == 'constant':
        # Tensión constante durante toda la simulación
        V_val = params.get('v_rms', 400.0)
        
        def vs_func(t):
            return V_val * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])
            
    elif voltage_type == 'dip': 
        # Hueco de tensión: V_ini -> V_hueco -> V_ini
        V_ini = params.get('v_rms_ini', 400.0)
        V_hueco = params.get('v_rms_hueco', 200.0)
        
        def vs_func(t):
            # Comprobamos si estamos dentro de la ventana de tiempo del hueco
            if t_ini <= t <= (t_ini + duracion):
                current_V = V_hueco
            else:
                current_V = V_ini  # Antes y después del hueco, tensión normal
                
            return current_V * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])

    elif voltage_type == 'fault': 
        # Falta trifásica: V_ini -> 0V -> V_ini (Despeje de falta)
        V_ini = params.get('v_rms_ini', 400.0)
        
        def vs_func(t):
            # Comprobamos si estamos dentro de la ventana de la falta
            if t_ini <= t <= (t_ini + duracion):
                current_V = 0.0
            else:
                current_V = V_ini  # Se despeja la falta y vuelve la tensión
                
            return current_V * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])

    elif voltage_type == 'imbalance': 
        # Desequilibrio: Pasa de régimen equilibrado a módulos/fases asimétricos
        V_ini = params.get('v_rms_ini', 400.0)
        v_pu = params.get('v_abc_pu', [1.0, 1.0, 1.0])
        # Convertimos los grados del input a radianes
        fases_rad = np.deg2rad(params.get('fases_abc', [0.0, -120.0, 120.0]))
        
        def vs_func(t):
            if t >= t_ini:
                # Sistema desequilibrado (usamos el vector v_pu y las fases personalizadas)
                return V_ini * K * np.array([
                    v_pu[0] * np.sin(omega_g * t + fases_rad[0]),
                    v_pu[1] * np.sin(omega_g * t + fases_rad[1]),
                    v_pu[2] * np.sin(omega_g * t + fases_rad[2])
                ])
            else:
                # Sistema equilibrado normal antes del evento
                return V_ini * K * np.array([
                    np.sin(omega_g * t),
                    np.sin(omega_g * t - 2*np.pi/3),
                    np.sin(omega_g * t + 2*np.pi/3)
                ])

    elif voltage_type == 'startup': 
        # Arranque: 0V antes de t_ini, y V_fin después
        V_fin = params.get('v_rms_fin', 400.0)
        
        def vs_func(t):
            current_V = V_fin if t >= t_ini else 0.0
            return current_V * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])
    elif voltage_type == 'swell':
        V_ini = params.get('v_rms_ini', 400.0)
        V_swell = params.get('v_rms_swell', V_ini * 1.2)
        def vs_func(t):
            current_V = V_swell if t_ini <= t <= (t_ini + duracion) else V_ini
            return current_V * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])

    elif voltage_type == 'single_phase':
        V_ini = params.get('v_rms_ini', 400.0)
        def vs_func(t):
            if t_ini <= t <= (t_ini + duracion):
                # La fase A se abre (0V), B y C continúan normales
                return V_ini * K * np.array([
                    0.0,
                    np.sin(omega_g * t - 2*np.pi/3),
                    np.sin(omega_g * t + 2*np.pi/3)
                ])
            return V_ini * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])

    elif voltage_type == 'phase_jump':
        V_ini = params.get('v_rms_ini', 400.0)
        salto_rad = np.deg2rad(params.get('salto_grados', 45.0))
        def vs_func(t):
            fase = salto_rad if t_ini <= t <= (t_ini + duracion) else 0.0
            return V_ini * K * np.array([
                np.sin(omega_g * t + fase),
                np.sin(omega_g * t - 2*np.pi/3 + fase),
                np.sin(omega_g * t + 2*np.pi/3 + fase)
            ])

    elif voltage_type == 'thd':
        V_ini = params.get('v_rms_ini', 400.0)
        thd_pct = params.get('thd_pct', 15.0) / 100.0
        # Simulación: 5º armónico (secuencia negativa) y 7º armónico (secuencia positiva)
        v5 = (thd_pct * 0.8) * V_ini
        v7 = (thd_pct * 0.2) * V_ini
        
        def vs_func(t):
            v_fund = V_ini * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])
            v_arm5 = v5 * np.array([
                np.sin(5 * omega_g * t),
                np.sin(5 * omega_g * t + 2*np.pi/3),
                np.sin(5 * omega_g * t - 2*np.pi/3)
            ])
            v_arm7 = v7 * np.array([
                np.sin(7 * omega_g * t),
                np.sin(7 * omega_g * t - 2*np.pi/3),
                np.sin(7 * omega_g * t + 2*np.pi/3)
            ])
            return K * (v_fund + v_arm5 + v_arm7)

    elif voltage_type == 'flicker':
        V_ini = params.get('v_rms_ini', 400.0)
        amp = params.get('flicker_amp', 5.0) / 100.0
        w_flicker = 2 * np.pi * params.get('flicker_freq', 5.0)
        
        def vs_func(t):
            # Modulación de amplitud (envolvente)
            mod = 1.0 + amp * np.sin(w_flicker * t)
            return V_ini * mod * K * np.array([
                np.sin(omega_g * t),
                np.sin(omega_g * t - 2*np.pi/3),
                np.sin(omega_g * t + 2*np.pi/3)
            ])        
    else:
        raise ValueError(f"Tipo de tensión '{voltage_type}' no reconocido")

    # ---------------------------------------------------------
    # 2. GENERADOR DE FUNCIÓN DE PAR DE CARGA (T_L)
    # ---------------------------------------------------------
    if torque_type == 'constant':
        # Par constante en el valor especificado
        T_val = params.get('t_load_val', params.get('Tn', 10.0)) # Usa Tn si t_load_val no existe
        
        def tl_func(t):
            return float(T_val)
            
    elif torque_type == 'zero':
        # Par nulo
        def tl_func(t):
            return 0.0
            
    elif torque_type == 'step':
        # Escalón: Pasa de T_ini a T_fin en el instante t_ini
        T_ini = params.get('t_load_ini', 0.0)
        T_fin = params.get('t_load_fin', 100.0)
        
        def tl_func(t):
            return float(T_fin) if t >= t_ini else float(T_ini)
        
    elif torque_type == 'ramp':
        # Rampa: Aumenta linealmente desde T_ini hasta T_fin
        T_ini = params.get('t_load_ini', 0.0)
        T_fin = params.get('t_load_fin', 10.0)
        t_ramp = params.get('t_ramp', 1.0)
        
        def tl_func(t):
            if t < t_ini:
                return float(T_ini)
            elif t <= t_ini + t_ramp:
                # Interpolación lineal (y = mx + b)
                return float(T_ini + (T_fin - T_ini) * ((t - t_ini) / t_ramp))
            else:
                return float(T_fin)

    elif torque_type == 'pulsating':
        # Carga pulsante: Constante + onda senoidal
        T_base = params.get('t_load_val', 10.0)
        A = params.get('t_amp', 5.0)
        w_carga = 2 * np.pi * params.get('t_freq', 2.0)
        
        def tl_func(t):
            if t >= t_ini:
                return float(T_base + A * np.sin(w_carga * (t - t_ini)))
            return float(T_base)

    elif torque_type == 'impact':
        # Impacto mecánico: Pico extremo y muy corto
        T_nom = params.get('t_load_val', 10.0)
        T_imp = params.get('t_impact', 50.0)
        dur_imp = params.get('t_dur_impact', 0.1)
        
        def tl_func(t):
            # Si estamos dentro de la ventana de impacto, aplicamos T_imp
            return float(T_imp) if t_ini <= t <= (t_ini + dur_imp) else float(T_nom)
                
    else:
        raise ValueError(f"Tipo de par '{torque_type}' no reconocido")

    return vs_func, tl_func