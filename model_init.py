import numpy as np
import sympy as sp
from induction_machine import get_im_sym_matrices

# Asumimos que la función get_im_sym_model que creamos antes está disponible.
# Si está en otro archivo, habría que hacer: from models import get_im_sym_model

def model_init(machine_type, model_id):
    """
    Inicializa los parámetros numéricos y calcula las matrices L inversa y R.
    
    Args:
        machine_type (str): 'IM', 'SM', etc.
        model_id (str): '1', '2', '3', '4'
        
    Returns:
        tuple: (L_inv, R, Npp, J, Kf, Vn, Tn, Pn)
    """
    
    # Inicializamos variables con None por seguridad
    Pn = Vn = Tn = Npp = J = Kf = None
    vR_s = vR_r = vL_ls = vL_lr = vL_m = None

    if machine_type == 'IM':
        # Definición de parámetros según el modelo
        if model_id == '2': # 37.3 kW, 460 V
            Pn = 37300
            Vn = 460
            vel_nom_rad = 1705 / 30 * np.pi
            Tn = Pn / vel_nom_rad
            Npp = 2
            
            vR_s = 0.087
            vR_r = 0.228
            vL_ls = 0.302 / (vel_nom_rad * Npp)
            vL_lr = 0.302 / (vel_nom_rad * Npp)
            vL_m = 13.08 / (vel_nom_rad * Npp)
            
            J = 1.662
            Kf = 198 / (vel_nom_rad ** 2)

        elif model_id == '3': # 373 kW, 2300 V
            Pn = 373000
            Vn = 2300
            vel_nom_rad = 1773 / 30 * np.pi
            Tn = Pn / vel_nom_rad
            Npp = 2
            
            vR_s = 0.262
            vR_r = 0.187
            vL_ls = 1.206 / (vel_nom_rad * Npp)
            vL_lr = 1.206 / (vel_nom_rad * Npp)
            vL_m = 54.02 / (vel_nom_rad * Npp)
            
            J = 11.09
            Kf = 1980 / (vel_nom_rad ** 2)

        elif model_id == '4': # 1679 kW, 2300 V
            Pn = 1679000
            Vn = 2300
            vel_nom_rad = 1786 / 30 * np.pi
            Tn = Pn / vel_nom_rad
            Npp = 2
            
            vR_s = 0.029
            vR_r = 0.022
            vL_ls = 0.226 / (vel_nom_rad * Npp)
            vL_lr = 0.226 / (vel_nom_rad * Npp)
            vL_m = 13.04 / (vel_nom_rad * Npp)
            
            J = 63.87
            Kf = 8900 / (vel_nom_rad ** 2)
            
        elif model_id == '8': # 30 KW, 460V
            Pn = 75000.0
            Vn = 400.0
            vel_nom_rad = 1750.0 / 30 * np.pi
            Tn = Pn / vel_nom_rad
            Npp = 2
            
            vR_s = 0.08
            vR_r = 0.15
            vL_ls = 0.3 / (vel_nom_rad * Npp)
            vL_lr = 0.3 / (vel_nom_rad * Npp)
            vL_m = 13.0 / (vel_nom_rad * Npp)
            
            J = 1.5
            Kf = 150.0 / vel_nom_rad

        else:
            raise ValueError(f"Modelo de motor '{model_id}' no encontrado.")
            
        # Cálculos auxiliares de inductancias (igual que en Matlab)
        # vL_ss = vL_ls + vL_m  (No se usa explícitamente en la inversión, pero está calculado)
        # vL_rr = vL_lr + vL_m
        vL_ms = (2/3) * vL_m  # Factor de corrección de la transformada

        # --- FASE 2: Cargar modelo simbólico y sustituir ---
        
        # 1. Obtenemos las ecuaciones simbólicas
        sym_model = get_im_sym_matrices()
        mats = sym_model['matrices']
        syms = sym_model['symbols']
        
        # 2. Creamos el diccionario de sustitución
        # Mapeamos: Símbolo -> Valor Numérico
        subs_dict = {
            syms['L_ms']: vL_ms,
            syms['L_lr']: vL_lr,
            syms['L_ls']: vL_ls
            # theta_s y theta_e desaparecen porque las matrices dq son constantes 
            # (o dependen de estados que se resuelven dinámicamente, 
            # pero en tu modelo simplificado L_dq suelen ser ctes tras la transformación)
        }

        # Función auxiliar para convertir Matriz SymPy a Array NumPy float
        def to_numpy_matrix(sympy_mat):
            # .subs hace la sustitución matemática
            # np.array lo convierte a formato numérico
            return np.array(sympy_mat.subs(subs_dict)).astype(np.float64)

        # 3. Evaluamos numéricamente las matrices
        L_sdq_n = to_numpy_matrix(mats['L_sdq'])
        L_srdq_n = to_numpy_matrix(mats['L_srdq'])
        # Nota: L_srdq_t en Matlab es la transpuesta simbólica. 
        # Podemos calcularla numéricamente transponiendo la numérica calculada arriba
        L_srdq_t_n = L_srdq_n.T 
        L_rdq_n = to_numpy_matrix(mats['L_rdq'])

        # 4. Construcción de la matriz completa y su inversa
        # En Matlab: inv([L_sdq, L_srdq; L_srdq_t, L_rdq])
        # En Python usamos np.block para juntar las sub-matrices
        L_full = np.block([
            [L_sdq_n,    L_srdq_n],
            [L_srdq_t_n, L_rdq_n]
        ])
        
        L_inv = np.linalg.inv(L_full)

        # 5. Matriz de Resistencias
        # En Matlab: diag([vR_s,vR_s,vR_r,vR_r])
        R = np.diag([vR_s, vR_s, vR_r, vR_r])

        return L_inv, R, Npp, J, Kf, Vn, Tn, Pn
            
    elif machine_type in ['TX_SECO', 'TX_SUB']:
        # Inicialización de parámetros para Transformadores
        if model_id == 'tx_s2':
            Pn = 500000        # 500 kVA
            Vn = 20000         # 20 kV primario
            Npp, J, Kf, Tn = 1, 0, 0, 0
            L_inv, R = np.array([[1]]), np.array([[1]])

        elif model_id == 'tx_p1':
            Pn = 30000000      # 30 MVA
            Vn = 115000        # 115 kV primario
            Npp, J, Kf, Tn = 1, 0, 0, 0
            L_inv, R = np.array([[1]]), np.array([[1]])

        elif model_id == 'tx_p2':
            Pn = 100000000     # 100 MVA
            Vn = 230000        # 230 kV primario
            Npp, J, Kf, Tn = 1, 0, 0, 0
            L_inv, R = np.array([[1]]), np.array([[1]])


        else:
            raise ValueError(f"Modelo de transformador '{model_id}' no encontrado.")

        return L_inv, R, Npp, J, Kf, Vn, Tn, Pn

    else:
        raise ValueError("El tipo de entrada no corresponde a un modelo válido")


# --- PRUEBA RÁPIDA ---
if __name__ == "__main__":
    try:
        # Simulamos cargar el modelo 2
        L_inv, R, Npp, J, Kf, Vn, Tn, Pn = model_init('IM', '2')
        
        print(f"Modelo cargado: Potencia {Pn/1000} kW")
        print("Matriz R (diagonal):")
        print(R)
        print("\nDimensiones de L_inv:", L_inv.shape)
        print("Valor L_inv[0,0]:", L_inv[0,0])
        
    except Exception as e:
        print(f"Error: {e}")