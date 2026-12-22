import sympy as sp
import numpy as np

def get_im_sym_matrices():
    """
    Devuelve un diccionario con las matrices simbólicas y los símbolos necesarios.
    
    """
    # 1. Definición de símbolos
    omega_s, theta_s, omega_e, theta_e = sp.symbols('omega_s theta_s omega_e theta_e')
    L_ls, L_lr, L_ms = sp.symbols('L_ls L_lr L_ms')
    
    # Constante racional para exactitud
    two_thirds = sp.Rational(2, 3)

    # 2. Definición de matrices (Copiamos la lógica anterior)
    # Transformadas
    T_ps = two_thirds * sp.Matrix([
        [sp.cos(theta_s), sp.cos(theta_s - 2*sp.pi/3), sp.cos(theta_s + 2*sp.pi/3)],
        [-sp.sin(theta_s), -sp.sin(theta_s - 2*sp.pi/3), -sp.sin(theta_s + 2*sp.pi/3)]
    ])
    T_is = sp.Matrix([
        [sp.cos(theta_s), sp.cos(theta_s - 2*sp.pi/3), sp.cos(theta_s + 2*sp.pi/3)],
        [-sp.sin(theta_s), -sp.sin(theta_s - 2*sp.pi/3), -sp.sin(theta_s + 2*sp.pi/3)]
    ]).T

    theta_diff = theta_s - theta_e
    T_pr = two_thirds * sp.Matrix([
        [sp.cos(theta_diff), sp.cos(theta_diff - 2*sp.pi/3), sp.cos(theta_diff + 2*sp.pi/3)],
        [-sp.sin(theta_diff), -sp.sin(theta_diff - 2*sp.pi/3), -sp.sin(theta_diff + 2*sp.pi/3)]
    ])
    T_ir = sp.Matrix([
        [sp.cos(theta_diff), sp.cos(theta_diff - 2*sp.pi/3), sp.cos(theta_diff + 2*sp.pi/3)],
        [-sp.sin(theta_diff), -sp.sin(theta_diff - 2*sp.pi/3), -sp.sin(theta_diff + 2*sp.pi/3)]
    ]).T

    # Inductancias
    L_s = sp.Matrix([
        [L_ls + L_ms, -L_ms/2, -L_ms/2],
        [-L_ms/2, L_ls + L_ms, -L_ms/2],
        [-L_ms/2, -L_ms/2, L_ls + L_ms]
    ])
    L_r = sp.Matrix([
        [L_lr + L_ms, -L_ms/2, -L_ms/2],
        [-L_ms/2, L_lr + L_ms, -L_ms/2],
        [-L_ms/2, -L_ms/2, L_lr + L_ms]
    ])
    L_sr = L_ms * sp.Matrix([
        [sp.cos(theta_e), sp.cos(theta_e + 2*sp.pi/3), sp.cos(theta_e - 2*sp.pi/3)],
        [sp.cos(theta_e - 2*sp.pi/3), sp.cos(theta_e), sp.cos(theta_e + 2*sp.pi/3)],
        [sp.cos(theta_e + 2*sp.pi/3), sp.cos(theta_e - 2*sp.pi/3), sp.cos(theta_e)]
    ])

    # 3. Cálculo y simplificación
    # Usamos trigsimp a veces es más potente que simplify para senos/cosenos
    L_sdq = sp.simplify(T_ps * L_s * T_is)
    L_rdq = sp.simplify(T_pr * L_r * T_ir)
    L_srdq = sp.simplify(T_ps * L_sr * T_ir) # Mutua estator-rotor vista desde dq
    
    # 4. Empaquetar resultados en un diccionario (equivalente a struct de Matlab)
    # Devolvemos también los símbolos para poder usarlos fuera
    return {
        'matrices': {
            'L_sdq': L_sdq,
            'L_rdq': L_rdq,
            'L_srdq': L_srdq
        },
        'symbols': {
            'L_ls': L_ls, 'L_lr': L_lr, 'L_ms': L_ms,
            'theta_s': theta_s, 'theta_e': theta_e
        }
    }

def im_state_space(t, x, vs_abc_func, omega_g, T_L_func, L_inv, R, Npp, J, Kf):
    """
    Función de espacio de estados para motor de inducción (equivalente a tu función para ode45).
    
    Args:
        t (float): Tiempo actual
        x (array): Vector de estados [lambda_sd, lambda_sq, lambda_rd, lambda_rq, omega_r, theta_e]
        vs_abc_func (callable): Función que recibe t y devuelve array (3,) con tensiones [va, vb, vc]
        omega_g (float): Velocidad síncrona (eléctrica)
        T_L_func (callable): Función que recibe t y devuelve el par de carga (float)
        L_inv (array): Matriz inversa de inductancias (4x4)
        R (array): Matriz de resistencias (4x4)
        Npp (int): Pares de polos
        J (float): Inercia
        Kf (float): Fricción
    """
    
    # 1. Desempaquetado de estados (para claridad en las fórmulas)
    # x es un array de numpy 1D
    lambda_sd = x[0]
    lambda_sq = x[1]
    lambda_rd = x[2]
    lambda_rq = x[3]
    omega_r   = x[4]
    theta_e   = x[5]

    # Vector de flujos completo (4,)
    lambda_dq = x[:4]

    # 2. Tensión en dq
    # Transformada Park estatórica
    # Nota: En Python np.cos espera radianes, igual que Matlab
    cos_t = np.cos(theta_e)
    cos_t_m = np.cos(theta_e - 2*np.pi/3)
    cos_t_p = np.cos(theta_e + 2*np.pi/3)
    
    sin_t = np.sin(theta_e)
    sin_t_m = np.sin(theta_e - 2*np.pi/3)
    sin_t_p = np.sin(theta_e + 2*np.pi/3)

    # Matriz T_ps (2x3)
    T_ps = (2/3) * np.array([
        [cos_t,  cos_t_m,  cos_t_p],
        [-sin_t, -sin_t_m, -sin_t_p]
    ])

    # Evaluamos la función de tensión (handle)
    # vs_abc_func(t) debe devolver un array o lista de 3 elementos
    v_abc_val = vs_abc_func(t) 
    
    # Producto matricial (@ es el operador para multiplicar matrices en Python)
    vs_dq = T_ps @ v_abc_val # Resultado forma (2,)

    # Vector de tensiones completo (4,) -> [vsd, vsq, 0, 0]
    # np.r_ es un truco útil de numpy para concatenar, similar a [A; B]
    v_dq = np.r_[vs_dq, 0, 0]

    # 3. Ecuaciones de los flujos
    # Corrientes (4,)
    i_dq = L_inv @ lambda_dq

    # 4. Ecuaciones diferenciales de los flujos
    # Términos cruzados (Cross coupling)
    # Cuidado con los índices: Python empieza en 0.
    # lambda_dq[0] es sd, [1] es sq, [2] es rd, [3] es rq
    
    term_estator = omega_g
    term_rotor   = omega_g - Npp * omega_r
    
    cross_coupling = np.array([
        -term_estator * lambda_sq,
         term_estator * lambda_sd,
        -term_rotor   * lambda_rq,
         term_rotor   * lambda_rd
    ])

    # dlambda_dq = v - R*i - Cross
    dlambda_dq = v_dq - (R @ i_dq) - cross_coupling

    # 5. Cálculo de par electromagnético
    i_sd = i_dq[0]
    i_sq = i_dq[1]
    
    # Fórmula del par
    T_e = 1.5 * Npp * (lambda_sd * i_sq - lambda_sq * i_sd)

    # 6. Ecuación mecánica
    # Evaluamos el par de carga
    T_load_val = T_L_func(t)
    
    domega_r = (1/J) * (T_e - T_load_val - Kf * omega_r)

    # 7. Integración del ángulo
    dtheta_e = omega_g

    # 8. Empaquetar derivadas
    # Debemos devolver un array 1D plano para que el solver lo entienda
    # np.concatenate une los arrays
    dx = np.concatenate((dlambda_dq, [domega_r], [dtheta_e]))
    
    return dx


def im_out(t, x_s, vs_abc_handle, T_L_handle, L_inv, Npp):
    """
    Post-procesamiento de los resultados de solve_ivp para el motor de inducción.
    
    t: array de tiempo (sol.t)
    x_s: matriz de estados (sol.y.T) -> (n_puntos, 6)
    vs_abc_handle: función que devuelve [va, vb, vc] dado t
    T_L_handle: función que devuelve el par de carga dado t
    """
    # 1. Extraer estados (usamos slicing de NumPy)
    # x_s suele venir como (6, n) de solve_ivp, si hiciste .T es (n, 6)
    lambda_sd = x_s[:, 0]
    lambda_sq = x_s[:, 1]
    lambda_rd = x_s[:, 2]
    lambda_rq = x_s[:, 3]
    omega_r   = x_s[:, 4]
    theta_e   = x_s[:, 5]
    
    n = len(t)
    
    # 2. Transformada de Park Vectorizada
    # Calculamos senos y cosenos para todos los puntos de golpe
    cos_th = np.cos(theta_e)
    sin_th = np.sin(theta_e)
    cos_th_240 = np.cos(theta_e - 2*np.pi/3)
    sin_th_240 = np.sin(theta_e - 2*np.pi/3)
    cos_th_120 = np.cos(theta_e + 2*np.pi/3)
    sin_th_120 = np.sin(theta_e + 2*np.pi/3)

    # Obtenemos tensiones abc para todo el vector de tiempo
    # Asumimos que vs_abc_handle acepta un vector o lo calculamos en lista
    v_abc = np.array([vs_abc_handle(ti) for ti in t]).T # (3, n)
    
    # Aplicamos la matriz de transformación punto a punto de forma eficiente
    vs_d = (2/3) * (cos_th*v_abc[0] + cos_th_240*v_abc[1] + cos_th_120*v_abc[2])
    vs_q = (2/3) * (-sin_th*v_abc[0] - sin_th_240*v_abc[1] - sin_th_120*v_abc[2])
    vdq = np.vstack([vs_d, vs_q])

    # 3. Cálculo de Corrientes (i = L_inv * lambda)
    # lambda_dq es (4, n)
    lambda_dq = x_s[:, 0:4].T 
    i_dq = L_inv @ lambda_dq # Multiplicación matricial (4, 4) @ (4, n)
    
    i_sd = i_dq[0, :]
    i_sq = i_dq[1, :]
    i_rd = i_dq[2, :]
    i_rq = i_dq[3, :]

    # 4. Par Electromagnético
    T_e = 1.5 * Npp * (lambda_sd * i_sq - lambda_sq * i_sd)

    # 5. Potencias
    p_e = 1.5 * (vs_d * i_sd + vs_q * i_sq)
    q_e = 1.5 * (vs_q * i_sd - vs_d * i_sq)
    
    p_mi = T_e * omega_r
    
    # Par de carga (evaluado en cada t)
    t_l_vec = np.array([T_L_handle(ti) for ti in t])
    p_m = t_l_vec * omega_r
    
    # Suavizado de medio ciclo (~8.3 ms) para eliminar el rizado de 120 Hz en el cálculo de eficiencia
    dt_med = np.median(np.diff(t)) if len(t) > 1 else 1e-3
    ventana = max(1, int(0.0083 / dt_med))
    kernel = np.ones(ventana) / ventana
    p_e_med = np.convolve(p_e, kernel, mode='same')
    p_m_med = np.convolve(p_m, kernel, mode='same')
    
    # Rendimiento acotado físicamente entre 0% y 99.5%
    rend_raw = np.divide(p_m_med, p_e_med, out=np.zeros_like(p_m_med), where=p_e_med > 1.0)
    rend = np.clip(rend_raw, 0.0, 0.995)

    # Agrupamos resultados de potencia
    power = np.vstack([p_e, q_e, p_mi, p_m, rend])

    return T_e, t_l_vec, omega_r, i_dq, vdq, power