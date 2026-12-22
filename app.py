# -*- coding: utf-8 -*-
"""
Created on Tue Mar  3 17:11:44 2026

@author: matas
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import ast

# Importamos tus funciones originales
from induction_machine import im_state_space, im_out 
from model_init import model_init 
from event_init import get_scenarios 
from transformer_model import tx_state_space, tx_out

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Simulador de Eventos Eléctricos", layout="wide")
titulo_principal = st.empty()

# --- BARRA LATERAL (ENTRADA DE DATOS) ---
st.sidebar.header("Configuración de Escenario")

# 1. Diccionarios de formato
nombres_maquina = {
    'IM': 'Motor de inducción',
    'TX_SECO': 'Transformador Seco (Distribución)',
    'TX_SUB': 'Transformador de Subestación (Potencia)'
}

modelos_maquina = {
    'IM': {
        '2': '37.3 kVA, 460 V',
        '3': '373 kW, 2300 V',
        '4': '1679 kW, 2300 V',
        '8': '30 KW, 460V'
    },
    'TX_SECO': {
        'tx_s2': '500 kVA, 20 kV / 400 V',
        'tx_s6': '225 kVA, 480 V / 208 V'
    },
    'TX_SUB': {
        'tx_p1': '30 MVA, 115 kV / 13.8 kV',
        'tx_p2': '100 MVA, 230 kV / 34.5 kV'
    }
}
nombres_tension = {
    'constant': 'Tensión constante',
    'dip': 'Hueco de tensión',
    'startup': 'Arranque',
    'imbalance': 'Tensión desequilibrada',
    'fault': 'Falta trifásica',
    'thd': 'Distorsión Armónica (THD)',
    'swell': 'Sobretensión (Swell / Overvoltage)',
    'single_phase': 'Pérdida de Fase',
    'flicker': 'Flicker (Fluctuaciones rápidas de tensión)',
    'phase_jump': 'Salto de Fase'
}
nombres_par = {
    'constant': 'Par constante',
    'zero': 'Par nulo',
    'step': 'Escalón',
    'ramp': 'Rampa de par (Arranque suave mecánico)',
    'pulsating': 'Carga Pulsante (Compresores de Pistón)',
    'impact': 'Impacto Mecánico (Atasco)'
}

# Diccionarios de información técnica
info_tension = {
    'constant': 'Aplica una tensión nominal constante durante toda la simulación. Ideal para analizar el régimen permanente y el punto de operación nominal.',
    'dip': 'Simula una caída temporal de la tensión (hueco o sag). Permite evaluar la pérdida transitoria de par y el pico de corriente al recuperarse la red.',
    'startup': 'Simula la conexión directa del motor a la red partiendo de cero. Útil para observar la elevada corriente de arranque (inrush) y el tiempo de aceleración.',
    'imbalance': 'Aplica tensiones asimétricas en magnitud o fase. Provoca componentes de secuencia negativa que generan oscilaciones de par (vibraciones) y sobrecalentamiento.',
    'fault': 'Simula un cortocircuito trifásico franco (0 V) temporal. Evalúa la respuesta dinámica (ride-through) y la contribución de corriente a la falta.',
    'thd': 'Inyecta armónicos distorsionando la onda senoidal pura. Muestra cómo la mala calidad de red genera pares pulsantes de alta frecuencia y pérdidas adicionales.',
    'swell': 'Aplica una sobretensión temporal (swell). Permite observar el aumento drástico de corriente reactiva debido a la saturación del núcleo magnético.',
    'single_phase': 'Abre una de las fases simulando la rotura de un cable o fusible. El motor continúa operando como monofásico, absorbiendo excesiva corriente por las fases sanas.',
    'flicker': 'Introduce fluctuaciones rápidas de amplitud. Provoca oscilaciones continuas en el par electromagnético y la velocidad del rotor.',
    'phase_jump': 'Aplica un cambio repentino en el ángulo de fase de la red, induciendo un transitorio eléctrico severo con impacto brusco en el par.'
}

info_par = {
    'constant': 'Aplica un par de carga constante desde el inicio. El motor debe vencer este par electromagnéticamente durante toda la simulación.',
    'zero': 'Funcionamiento en vacío. El único par que vence el motor es el de su propia inercia y la fricción mecánica del eje.',
    'step': 'Introduce un cambio brusco (escalón) en el par de carga en un instante determinado. Útil para analizar el tiempo de estabilización.',
    'ramp': 'Aumenta el par de carga de forma gradual (lineal). Simula acoplamientos suaves como embragues mecánicos, evitando transitorios violentos.',
    'pulsating': 'Suma una oscilación senoidal al par base. Representa cargas periódicas como compresores de pistón o molinos, evaluando el efecto flicker.',
    'impact': 'Aplica un pico de par extremo y muy corto. Simula un atasco mecánico transitorio o un bloqueo momentáneo del eje.'
}

# Diccionario interno para saber la tensión nominal por defecto de cada modelo
tensiones_nominales = {
    '2': 460.0,
    '3': 2300.0,
    '4': 2300.0,
    'tx_s2': 20000.0, # 20 kV
    'tx_p1': 115000.0, # 115 kV
    'tx_p2': 230000.0, # 230 kV
    'tx_s6': 480.0,
    '8': 400.0
}

# 2. Desplegables principales
machine_type = st.sidebar.selectbox("Tipo de máquina", options=list(nombres_maquina.keys()), format_func=lambda x: nombres_maquina[x])

# Actualiza el título principal dinámicamente según la máquina seleccionada
titulo_principal.title(f"⚡ Simulador de Eventos en {nombres_maquina[machine_type]}")

model_id = st.sidebar.selectbox("Modelo", options=list(modelos_maquina[machine_type].keys()), format_func=lambda x: modelos_maquina[machine_type][x])

# ==========================================
# NUEVO: CREADOR DE MODELOS EN CÓDIGO FUENTE
# ==========================================
import re
import importlib
import model_init as mod_init_module

def inyectar_modelo_en_archivos(m_type, nuevo_id, etiqueta, params_dict):
    """Inyecta el nuevo modelo directamente en model_init.py y app.py."""
    ruta_app = __file__
    ruta_model = mod_init_module.__file__

    # 1. Actualizar model_init.py
    with open(ruta_model, 'r', encoding='utf-8') as f:
        codigo_model = f.read()

    if f"model_id == '{nuevo_id}'" in codigo_model:
        return False, f"⚠️ El ID '{nuevo_id}' ya existe en model_init.py."

    if etiqueta.strip() in modelos_maquina[m_type].values():
        return False, f"⚠️ Ya existe un modelo llamado '{etiqueta}'."

    if m_type == 'IM':
        bloque_nuevo = (
            f"        elif model_id == '{nuevo_id}': # {etiqueta}\n"
            f"            Pn = {params_dict['Pn']}\n"
            f"            Vn = {params_dict['Vn']}\n"
            f"            vel_nom_rad = {params_dict['rpm']} / 30 * np.pi\n"
            f"            Tn = Pn / vel_nom_rad\n"
            f"            Npp = {int(params_dict['Npp'])}\n"
            f"            \n"
            f"            vR_s = {params_dict['vR_s']}\n"
            f"            vR_r = {params_dict['vR_r']}\n"
            f"            vL_ls = {params_dict['X_ls']} / (vel_nom_rad * Npp)\n"
            f"            vL_lr = {params_dict['X_lr']} / (vel_nom_rad * Npp)\n"
            f"            vL_m = {params_dict['X_m']} / (vel_nom_rad * Npp)\n"
            f"            \n"
            f"            J = {params_dict['J']}\n"
            f"            Kf = {params_dict['Kf_factor']} / vel_nom_rad\n\n"
        )
        patron_ancla = r"(        else:\r?\n            raise ValueError\(f\"Modelo de motor)"
    else:
        bloque_nuevo = (
            f"        elif model_id == '{nuevo_id}':\n"
            f"            Pn = {params_dict['Pn']}        # {etiqueta}\n"
            f"            Vn = {params_dict['Vn']}        # Tensión primario (V)\n"
            f"            V2n = {params_dict['V2n']}      # Tensión secundario (V)\n"
            f"            freq = {params_dict['freq']}    # Frecuencia (Hz)\n"
            f"            conexion = '{params_dict['conexion']}'\n"
            f"            ucc = {params_dict['ucc']}      # Tensión cortocircuito (%)\n"
            f"            Pcu = {params_dict['Pcu']}      # Pérdidas cobre (W)\n"
            f"            Pfe = {params_dict['Pfe']}      # Pérdidas vacío (W)\n"
            f"            I0 = {params_dict['I0']}        # Corriente vacío (%)\n"
            f"            Npp, J, Kf, Tn = 1, 0, 0, 0\n"
            f"            L_inv, R = np.array([[1]]), np.array([[1]])\n\n"
        )
        patron_ancla = r"(        else:\r?\n            raise ValueError\(f\"Modelo de transformador)"

    if not re.search(patron_ancla, codigo_model):
        return False, "No se encontró el punto de inserción en model_init.py."

    codigo_model_act = re.sub(patron_ancla, bloque_nuevo + r"\1", codigo_model, count=1)

    # 2. Actualizar diccionarios en app.py
    with open(ruta_app, 'r', encoding='utf-8') as f:
        codigo_app = f.read()

    # Insertar en modelos_maquina[m_type]
    def agregar_entrada_dict(bloque_texto, clave_nueva, valor_nuevo, indent="        "):
        lineas = bloque_texto.splitlines()
        for i in range(len(lineas) - 1, -1, -1):
            if lineas[i].strip() and not lineas[i].strip().startswith('#'):
                parte_cod, sep, parte_com = lineas[i].partition('#')
                if not parte_cod.rstrip().endswith(',') and not parte_cod.rstrip().endswith('{'):
                    lineas[i] = parte_cod.rstrip() + "," + (" #" + parte_com if sep else "")
                break
        lineas.append(f"{indent}'{clave_nueva}': {valor_nuevo}")
        return "\n".join(lineas)

    patron_maq = rf"('{m_type}'\s*:\s*\{{[\s\S]*?)(\r?\n    \}})"
    match_maq = re.search(patron_maq, codigo_app)
    if match_maq:
        bloque_maq_act = agregar_entrada_dict(match_maq.group(1), nuevo_id, f"'{etiqueta}'", indent="        ")
        codigo_app = codigo_app[:match_maq.start()] + bloque_maq_act + match_maq.group(2) + codigo_app[match_maq.end():]

    # Insertar en tensiones_nominales
    patron_ten = r"(tensiones_nominales\s*=\s*\{[\s\S]*?)(\r?\n\})"
    match_ten = re.search(patron_ten, codigo_app)
    if match_ten:
        bloque_ten_act = agregar_entrada_dict(match_ten.group(1), nuevo_id, f"{float(params_dict['Vn'])}", indent="    ")
        codigo_app = codigo_app[:match_ten.start()] + bloque_ten_act + match_ten.group(2) + codigo_app[match_ten.end():]

    # Guardar ambos archivos en disco
    with open(ruta_model, 'w', encoding='utf-8') as f:
        f.write(codigo_model_act)
    with open(ruta_app, 'w', encoding='utf-8') as f:
        f.write(codigo_app)

    importlib.reload(mod_init_module)
    return True, f"✅ Modelo '{etiqueta}' registrado en el código fuente."

def eliminar_modelo_de_archivos(m_type, id_a_borrar):
    """Elimina un modelo existente de model_init.py y app.py (incluso si solo existe en uno)."""
    if len(modelos_maquina[m_type]) <= 1:
        return False, "⚠️ No puedes eliminar el único modelo disponible en esta categoría."

    ruta_app = __file__
    ruta_model = mod_init_module.__file__

    # 1. Eliminar bloque if/elif en model_init.py (cualquier nivel de sangría)
    with open(ruta_model, 'r', encoding='utf-8') as f:
        lineas_model = f.readlines()

    nuevas_lineas_model = []
    saltando = False
    sangria_bloque = 0
    encontrado_en_model = False

    patron_inicio = re.compile(rf"^([ \t]*)(?:elif|if)\s+model_id\s*==\s*['\"]{re.escape(id_a_borrar)}['\"]\s*:")

    for linea in lineas_model:
        if not saltando:
            m = patron_inicio.match(linea)
            if m:
                saltando = True
                encontrado_en_model = True
                sangria_bloque = len(m.group(1))
                continue
            nuevas_lineas_model.append(linea)
        else:
            # Sigue saltando hasta encontrar otra línea no vacía con sangría <= a la del elif/if
            if linea.strip() == "":
                continue
            sangria_actual = len(linea) - len(linea.lstrip(' \t'))
            if sangria_actual <= sangria_bloque:
                saltando = False
                nuevas_lineas_model.append(linea)

    # 2. Eliminar entrada en modelos_maquina y tensiones_nominales en app.py
    with open(ruta_app, 'r', encoding='utf-8') as f:
        codigo_app = f.read()

    patron_linea = rf"^[ \t]*['\"]{re.escape(id_a_borrar)}['\"]\s*:[^\r\n]*\r?\n"
    codigo_app_act, n_app = re.subn(patron_linea, "", codigo_app, flags=re.MULTILINE)

    if not encontrado_en_model and n_app == 0:
        return False, f"⚠️ No se encontró '{id_a_borrar}' en ninguno de los archivos."

    if encontrado_en_model:
        texto_model = "".join(nuevas_lineas_model)
        # Convierte el primer 'elif model_id ==' después de un ':' en 'if model_id =='
        texto_model = re.sub(
            r"(:\s*\r?\n(?:[ \t]*#[^\r\n]*\r?\n|\s*\r?\n)*[ \t]*)elif(\s+model_id\s*==)",
            r"\1if\2",
            texto_model
        )
        with open(ruta_model, 'w', encoding='utf-8') as f:
            f.write(texto_model)

    if n_app > 0:
        with open(ruta_app, 'w', encoding='utf-8') as f:
            f.write(codigo_app_act)

    importlib.reload(mod_init_module)
    return True, f"🗑️ Modelo '{id_a_borrar}' eliminado correctamente."

if "tx_reset_count" not in st.session_state:
    st.session_state.tx_reset_count = 0

with st.sidebar.expander("🛠️ Gestionar Modelos en Código Fuente"):
    st.caption(f"Categoría activa: **{nombres_maquina[machine_type]}**")
    
    # --- SECCIÓN A: AÑADIR NUEVO MODELO ---
    if machine_type == 'IM':
        with st.form("form_nuevo_modelo_im", clear_on_submit=True):
            sug_id = str(len(modelos_maquina['IM']) + 1)
            nuevo_id = st.text_input("ID interno del modelo", value=sug_id)
            etiqueta = st.text_input("Nombre visible", placeholder="Ej: 75 kW, 400 V")
            c_m1, c_m2 = st.columns(2)
            pn_in = c_m1.number_input("Potencia Pn (W)", value=75000.0, step=1000.0)
            vn_in = c_m2.number_input("Tensión Vn (V)", value=400.0, step=10.0)
            rpm_in = c_m1.number_input("Velocidad (RPM)", value=1750.0, step=10.0)
            npp_in = c_m2.number_input("Pares Polos (Npp)", min_value=1, value=2, step=1)
            vrs_in = c_m1.number_input("R estátor vR_s (Ω)", value=0.08, format="%.4f")
            vrr_in = c_m2.number_input("R rotor vR_r (Ω)", value=0.15, format="%.4f")
            xls_in = c_m1.number_input("Reactancia X_ls (Ω)", value=0.30, format="%.4f")
            xlr_in = c_m2.number_input("Reactancia X_lr (Ω)", value=0.30, format="%.4f")
            xm_in = c_m1.number_input("Reactancia X_m (Ω)", value=13.0, format="%.4f")
            j_in = c_m2.number_input("Inercia J (kg·m²)", value=1.50, format="%.4f")
            kf_in = st.number_input("Factor Fricción (P_fw en W)", value=150.0)
            
            params_form = {
                'Pn': pn_in, 'Vn': vn_in, 'rpm': rpm_in, 'Npp': npp_in,
                'vR_s': vrs_in, 'vR_r': vrr_in, 'X_ls': xls_in, 'X_lr': xlr_in,
                'X_m': xm_in, 'J': j_in, 'Kf_factor': kf_in
            }
            if st.form_submit_button("💾 Registrar en Código Fuente", use_container_width=True):
                if not nuevo_id.strip() or not etiqueta.strip():
                    st.error("⚠️ Debes indicar un ID y un nombre visible.")
                else:
                    ok, msg = inyectar_modelo_en_archivos(machine_type, nuevo_id.strip(), etiqueta.strip(), params_form)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
    else:
        with st.container(border=True):
            rc = st.session_state.tx_reset_count
            prefijo = "tx_s" if machine_type == "TX_SECO" else "tx_p"
            
            # Busca el primer ID libre (ej. tx_s3)
            idx_libre = 1
            while f"{prefijo}{idx_libre}" in modelos_maquina[machine_type]:
                idx_libre += 1
            sug_id = f"{prefijo}{idx_libre}"
            
            nuevo_id = st.text_input("ID interno del modelo", value=sug_id, key=f"id_{rc}")

            tab_placa, tab_ensayos = st.tabs(["1. Datos de Placa", "2. Ensayos / Circuito"])

            with tab_placa:
                s_kva = st.number_input("Potencia Nominal S (kVA)", min_value=1.0, value=100.0, step=25.0, key=f"skva_{rc}")
                v1_v = st.number_input("Tensión Primario V1n (V)", min_value=100.0, value=13200.0, step=100.0, key=f"v1_{rc}")
                v2_v = st.number_input("Tensión Secundario V2n (V)", min_value=10.0, value=400.0, step=10.0, key=f"v2_{rc}")

                col1, col2 = st.columns(2)
                with col1:
                    freq_hz = st.selectbox("Frecuencia (Hz)", [50, 60], index=0, key=f"freq_{rc}")
                with col2:
                    grupo_con = st.selectbox("Conexión", ["Dyn11", "Yyn0", "Dd0", "Monofásico"], index=0, key=f"con_{rc}")

            with tab_ensayos:
                ucc_pct = st.number_input("Tensión Cortocircuito ucc (%)", min_value=0.5, max_value=25.0, value=4.0, step=0.1, key=f"ucc_{rc}")
                pcu_w = st.number_input("Pérdidas en Cobre Pcu (W)", min_value=0.0, value=1500.0, step=50.0, key=f"pcu_{rc}")
                pfe_w = st.number_input("Pérdidas en Vacío Pfe (W)", min_value=0.0, value=250.0, step=25.0, key=f"pfe_{rc}")
                i0_pct = st.number_input("Corriente de Vacío I0 (%)", min_value=0.05, max_value=15.0, value=1.0, step=0.05, key=f"i0_{rc}")

            v1_str = f"{v1_v/1000:g} kV" if v1_v >= 1000 else f"{v1_v:g} V"
            v2_str = f"{v2_v/1000:g} kV" if v2_v >= 1000 else f"{v2_v:g} V"
            nombre_sugerido = f"{s_kva:g} kVA, {v1_str} / {v2_str}"

            etiqueta = st.text_input("Nombre visible", value=nombre_sugerido, key=f"etiq_{rc}")

            if st.button("💾 Registrar en Código Fuente", use_container_width=True, key=f"btn_guardar_tx_{rc}"):
                if not nuevo_id.strip() or not etiqueta.strip():
                    st.error("⚠️ Debes indicar un ID y un nombre visible.")
                else:
                    params_form = {
                        'Pn': s_kva * 1000.0,
                        'Vn': v1_v,
                        'V2n': v2_v,
                        'freq': freq_hz,
                        'conexion': grupo_con,
                        'ucc': ucc_pct,
                        'Pcu': pcu_w,
                        'Pfe': pfe_w,
                        'I0': i0_pct
                    }
                    ok, msg = inyectar_modelo_en_archivos(machine_type, nuevo_id.strip(), etiqueta.strip(), params_form)
                    if ok:
                        st.session_state.tx_reset_count += 1  # Fuerza limpieza total de campos
                        st.toast(msg)
                        st.rerun()
                    else:
                        st.error(msg)

    # --- SECCIÓN B: ELIMINAR MODELO EXISTENTE ---
    st.divider()
    st.markdown("**🗑️ Eliminar Modelo Existente**")
    mod_a_borrar = st.selectbox(
        "Selecciona el modelo a borrar",
        options=list(modelos_maquina[machine_type].keys()),
        format_func=lambda x: f"{modelos_maquina[machine_type][x]} ({x})",
        key="sel_borrar_modelo"
    )
    if st.button("Eliminar modelo seleccionado", type="secondary", use_container_width=True, key="btn_borrar_modelo"):
        ok_del, msg_del = eliminar_modelo_de_archivos(machine_type, mod_a_borrar)
        if ok_del:
            st.toast(msg_del)
            st.rerun()
        else:
            st.error(msg_del)

voltage_case = st.sidebar.selectbox("Evento de tensión", options=list(nombres_tension.keys()), format_func=lambda x: nombres_tension[x])

# Condicionamos la aparición del menú de par mecánico solo para motores
if machine_type == 'IM':
    torque_case = st.sidebar.selectbox("Perfil de par de carga", options=list(nombres_par.keys()), format_func=lambda x: nombres_par[x])
else:
    # Si es transformador, asignamos un valor por defecto internamente para evitar errores, pero no lo mostramos
    torque_case = 'constant'

# --- PANEL DESPLEGABLE DE INFORMACIÓN ---
with st.sidebar.expander("ℹ️ Información del Escenario"):
    st.markdown(f"**⚡ {nombres_tension[voltage_case]}**")
    st.write(info_tension[voltage_case])
    
    # Solo mostramos la información del par mecánico si aplica
    if machine_type == 'IM':
        st.markdown(f"**⚙️ {nombres_par[torque_case]}**")
        st.write(info_par[torque_case])

# ==========================================
# INICIALIZACIÓN DE SEGURIDAD (Añadir aquí)
# ==========================================
v_rms = v_rms_ini = v_rms_hueco = v_rms_swell = v_rms_fin = 0.0
duracion_evento = salto_grados = thd_pct = flicker_amp = flicker_freq = 0.0
t_load_val = t_load_ini = t_load_fin = t_ramp = t_amp = t_freq = t_impact = t_dur_impact = 0.0
omega_pu = 1.0

# --- NUEVAS VARIABLES DE SEGURIDAD PARA EL TRANSFORMADOR ---
tipo_carga = "Resistiva pura"
potencia_carga = 0.0
fp_carga = 1.0

# ==========================================
# SECCIÓN: PARÁMETROS ELÉCTRICOS (Desplegable)
# ==========================================
with st.sidebar.expander("🔌 Parámetros Eléctricos", expanded=True):
    v_nom_defecto = tensiones_nominales[model_id]

    if voltage_case == 'constant':
        v_rms = st.number_input("Tensión RMS fase-fase (V)", value=v_nom_defecto, step=10.0)
        frecuencia = st.number_input("Frecuencia de Red (Hz)", value=60.0, step=1.0)

    elif voltage_case in ['dip', 'fault', 'imbalance', 'swell', 'single_phase', 'phase_jump']:
        v_rms_ini = st.number_input("Tensión RMS inicial (V)", value=v_nom_defecto, step=10.0)
        frecuencia = st.number_input("Frecuencia de Red (Hz)", value=60.0, step=1.0)
        
        if voltage_case in ['dip', 'fault', 'swell', 'single_phase', 'phase_jump']:
            duracion_evento = st.number_input("Duración del evento (s)", min_value=0.01, value=0.5, step=0.1)
        
        if voltage_case == 'dip':
            v_rms_hueco = st.number_input("Tensión RMS durante hueco (V)", value=v_nom_defecto*0.5, step=10.0)
        elif voltage_case == 'swell':
            v_rms_swell = st.number_input("Tensión RMS sobretensión (V)", value=v_nom_defecto*1.2, step=10.0)
        elif voltage_case == 'phase_jump':
            salto_grados = st.number_input("Salto de fase (grados)", value=45.0, step=5.0)
            
        elif voltage_case == 'imbalance':
            st.markdown("**Vectores de Desequilibrio**")
            v_abc_str = st.text_input("Tensiones abc (p.u.)", value="[1.00, 0.95, 1.01]")
            fases_abc_str = st.text_input("Desfases abc (grados)", value="[0, -110, 125]")

    elif voltage_case == 'thd':
        v_rms_ini = st.number_input("Tensión RMS (V)", value=v_nom_defecto, step=10.0)
        frecuencia = st.number_input("Frecuencia (Hz)", value=60.0, step=1.0)
        thd_pct = st.slider("Tasa de THD (%)", 0.0, 30.0, 15.0)

    elif voltage_case == 'flicker':
        v_rms_ini = st.number_input("Tensión RMS (V)", value=v_nom_defecto, step=10.0)
        frecuencia = st.number_input("Frecuencia (Hz)", value=60.0, step=1.0)
        flicker_amp = st.slider("Amplitud fluctuación (%)", 0.0, 20.0, 5.0)
        flicker_freq = st.number_input("Frecuencia Flicker (Hz)", value=5.0, step=0.5)

    elif voltage_case == 'startup':
        v_rms_fin = st.number_input("Tensión RMS final (V)", value=v_nom_defecto, step=10.0)
        frecuencia = st.number_input("Frecuencia de Red (Hz)", value=60.0, step=1.0)


# ==========================================
# SECCIÓN: PARÁMETROS MECÁNICOS O CARGA ELÉCTRICA (Desplegable)
# ==========================================
if machine_type == 'IM':
    with st.sidebar.expander("⚙️ Parámetros Mecánicos", expanded=True):
        omega_pu = st.number_input("Velocidad inicial (p.u.)", value=1.00, step=0.01, format="%.2f")

        if torque_case == 'constant':
            t_load_val = st.number_input("Par de carga (Nm)", value=10.0, step=5.0)
            
        elif torque_case == 'step':
            t_load_ini = st.number_input("Par inicial (Nm)", value=0.0, step=5.0)
            t_load_fin = st.number_input("Par final (Nm)", value=20.0, step=5.0)
            
        elif torque_case == 'ramp':
            t_load_ini = st.number_input("Par inicial (Nm)", value=0.0, step=5.0)
            t_load_fin = st.number_input("Par final (Nm)", value=20.0, step=5.0)
            t_ramp = st.number_input("Tiempo de rampa (s)", min_value=0.1, value=1.0, step=0.1)
            
        elif torque_case == 'pulsating':
            t_load_val = st.number_input("Par base (Nm)", value=10.0, step=5.0)
            t_amp = st.number_input("Amplitud de pulsación (Nm)", value=5.0, step=1.0)
            t_freq = st.number_input("Frecuencia de oscilación (Hz)", value=2.0, step=0.5)
            
        elif torque_case == 'impact':
            t_load_val = st.number_input("Par nominal (Nm)", value=10.0, step=5.0)
            t_impact = st.number_input("Par de impacto (Nm)", value=50.0, step=10.0)
            t_dur_impact = st.number_input("Duración del impacto (s)", min_value=0.01, value=0.1, step=0.05)
else:
    with st.sidebar.expander("🔌 Carga Eléctrica (Secundario)", expanded=True):
        st.write("Configuración de carga conectada al transformador")
        tipo_carga = st.selectbox("Tipo de Carga", ["Resistiva pura", "Inductiva (RL)", "Capacitiva (RC)"])
        potencia_carga = st.number_input("Potencia consumida (kVA)", value=50.0)
        fp_carga = st.slider("Factor de Potencia", 0.1, 1.0, 0.9)

# ==========================================
# SECCIÓN: TIEMPOS DE SIMULACIÓN (Desplegable)
# ==========================================
with st.sidebar.expander("⏱️ Tiempos de Simulación", expanded=True):
    t_event = st.number_input("Instante del evento (s)", min_value=0.0, value=0.5, step=0.1)
    t_final = st.number_input("Tiempo final de simulación (s)", min_value=0.1, value=2.0, step=0.1)


# --- BOTÓN DE EJECUCIÓN (EN LA PÁGINA PRINCIPAL) ---
st.markdown("### Iniciar Simulación")
# st.info("👈 Revisa los parámetros en el menú lateral antes de ejecutar.")

# Usamos st.button en lugar de st.sidebar.button
# type="primary" lo pinta de rojo/azul (según tu tema) en vez de gris
# use_container_width=True hace que ocupe todo el ancho disponible
if st.button("🚀 Ejecutar Simulación", type="primary", use_container_width=True):
    
    #with st.status("Ejecutando simulación numérica...", expanded=True) as status:
    
    # 7. Pre-procesado de vectores (Convertir texto a listas de Python)
    v_abc_pu = [1.0, 1.0, 1.0] # Valores por defecto de seguridad
    fases_abc = [0.0, -120.0, 120.0]
    
    if voltage_case == 'imbalance':
        try:
            # ast.literal_eval convierte el string "[1, 0.9]" en una lista real de Python de forma segura
            v_abc_pu = ast.literal_eval(v_abc_str)
            fases_abc = ast.literal_eval(fases_abc_str)
        except Exception as e:
            st.error("⚠️ Error en el formato de los vectores. Usa corchetes y comas, ej: [1.0, 0.95, 1.01]")
            st.stop() # Detiene la ejecución para que el usuario corrija el error

    with st.status("Ejecutando simulación numérica...", expanded=True) as status:
        
        L_inv, R, Npp, J, Kf, Vn_model, Tn, Pn = model_init(machine_type, model_id)

        # Margen de estabilización
        T_STAB = 5.0 
        t_event_interno = t_event + T_STAB # El evento ocurre 5s más tarde internamente

        # 8. Empaquetamos todo en sim_params
        sim_params = {
          'Vn': tensiones_nominales[model_id], 
            'Tn': Tn, 
            't_ini': t_event_interno,
            'omega_g': 2 * np.pi * frecuencia,
            
            'duracion': duracion_evento if voltage_case in ['dip', 'fault', 'swell', 'single_phase', 'phase_jump'] else None,
            
            # Variables eléctricas dinámicas
            'v_rms': v_rms if voltage_case == 'constant' else None,
            'v_rms_ini': v_rms_ini if voltage_case in ['dip', 'fault', 'imbalance', 'swell', 'single_phase', 'phase_jump', 'thd', 'flicker'] else None,
            'v_rms_hueco': v_rms_hueco if voltage_case == 'dip' else None,
            'v_rms_swell': v_rms_swell if voltage_case == 'swell' else None,
            'v_rms_fin': v_rms_fin if voltage_case == 'startup' else None,
            'v_abc_pu': v_abc_pu,
            'fases_abc': fases_abc,
            'salto_grados': salto_grados if voltage_case == 'phase_jump' else None,
            'thd_pct': thd_pct if voltage_case == 'thd' else None,
            'flicker_amp': flicker_amp if voltage_case == 'flicker' else None,
            'flicker_freq': flicker_freq if voltage_case == 'flicker' else None,
            
            # Variables mecánicas dinámicas
            't_load_val': t_load_val if torque_case in ['constant', 'pulsating', 'impact'] else None,
            't_load_ini': t_load_ini if torque_case in ['step', 'ramp'] else None,
            't_load_fin': t_load_fin if torque_case in ['step', 'ramp'] else None,
            't_ramp': t_ramp if torque_case == 'ramp' else None,
            't_amp': t_amp if torque_case == 'pulsating' else None,
            't_freq': t_freq if torque_case == 'pulsating' else None,
            't_impact': t_impact if torque_case == 'impact' else None,
            't_dur_impact': t_dur_impact if torque_case == 'impact' else None
        }

        # Generamos escenarios pasando el diccionario expandido
        st.write("Generando escenarios...")
        vs_handle, tl_handle = get_scenarios(voltage_case, torque_case, sim_params)

        t_span = (0, t_final + T_STAB)
        
        # --- BIFURCACIÓN DE MODELOS MATEMÁTICOS ---
        if machine_type == 'IM':
            # --- MODELO MOTOR DE INDUCCIÓN ---
            st.write("Resolviendo ODE Motor (RK45)...")
            x0 = np.zeros(6)
            omega_s = 2 * np.pi * frecuencia / Npp
            x0[4] = omega_pu * omega_s

            sol = solve_ivp(
                fun=lambda t, x: im_state_space(t, x, vs_handle, sim_params['omega_g'], tl_handle, L_inv, R, Npp, J, Kf),
                t_span=t_span, y0=x0, method='RK45', max_step=1e-3
            )
            
            st.write("Calculando magnitudes de salida...")
            Te, TL_vec, wr, idq, vdq, pwr = im_out(sol.t, sol.y.T, vs_handle, tl_handle, L_inv, Npp)
            
            # Recorte del transitorio inicial
            idx_valid = np.where(sol.t >= T_STAB)[0]
            t_plot = sol.t[idx_valid] - T_STAB
            
            # Guardamos datos específicos del motor
            st.session_state.datos_sim = {
                'tipo': 'IM', 't_plot': t_plot, 'wr': wr[idx_valid], 'Te': Te[idx_valid], 
                'TL_vec': TL_vec[idx_valid], 'idq': idq[:, idx_valid], 'pwr': pwr[:, idx_valid], 'vdq': vdq[:, idx_valid]
            }

        else:
            # --- MODELO TRANSFORMADOR ---
            st.write("Resolviendo ODE Transformador (BDF)...")
            # 9 estados iniciales nulos: 3 flujos, 3 corrientes de carga, 3 voltajes capacitivos
            x0 = np.zeros(9)
            
            # Nota: Usamos RK23 o Radau porque los transformadores saturados generan sistemas rígidos (stiff)
            # CAMBIO: Usar BDF para sistemas rígidos
            sol = solve_ivp(
                fun=lambda t, x: tx_state_space(t, x, vs_handle, sim_params['omega_g'], tipo_carga, potencia_carga, fp_carga, sim_params),
                t_span=t_span, y0=x0, method='BDF', max_step=1e-3 
            )
            
            st.write("Calculando magnitudes del transformador...")
            v_prim, v_sec, i_prim, flujo = tx_out(sol.t, sol.y.T, vs_handle)
            
            # Recorte del transitorio inicial
            idx_valid = np.where(sol.t >= T_STAB)[0]
            t_plot = sol.t[idx_valid] - T_STAB
            
            # Guardamos datos específicos del transformador
            st.session_state.datos_sim = {
                'tipo': 'TX', 't_plot': t_plot, 'v_prim': v_prim[idx_valid], 
                'v_sec': v_sec[idx_valid], 'i_prim': i_prim[idx_valid], 'flujo': flujo[idx_valid],
                'Pn': Pn
            }

        # Reiniciamos la animación por si había una anterior
        st.session_state.frame = 1
        st.session_state.playing = False

        status.update(label="Simulación completada", state="complete", expanded=False)

else:
    st.info("👈 Ajusta los parámetros en el panel izquierdo y pulsa 'Ejecutar' para ver la simulación.")

# --- ZONA DE VISUALIZACIÓN (FUERA DEL BOTÓN) ---
# Si existen datos en la memoria, mostramos todo el panel
if 'datos_sim' in st.session_state:
    import copy
    import pandas as pd
    import time

    # 1. Recuperamos los datos de la memoria
    datos = st.session_state.datos_sim
    tipo_sim = datos.get('tipo', 'IM')
    t_plot = datos['t_plot']
    total_frames = len(t_plot)
    
    # Extraemos variables de forma segura según la máquina
    if tipo_sim == 'IM':
        wr = datos['wr']
        Te = datos['Te']
        TL_vec = datos['TL_vec']
        idq = datos['idq']
        pwr = datos['pwr']
        vdq = datos['vdq']
    else:
        v_prim = datos['v_prim']
        v_sec = datos['v_sec']
        i_prim = datos['i_prim']
        flujo = datos['flujo']

    st.markdown("---")

    # ==========================================
    # BARRA DE GESTIÓN MULTIESCENARIO (PUNTO 2)
    # ==========================================
    col_ref1, col_ref2, col_ref3 = st.columns([1.3, 1, 2.2])
    with col_ref1:
        if st.button("📌 Fijar simulación actual como Referencia", use_container_width=True):
            st.session_state.datos_ref = copy.deepcopy(datos)
            if tipo_sim == 'IM':
                st.session_state.datos_ref['etiqueta'] = f"{modelos_maquina[machine_type][model_id]} | {nombres_tension[voltage_case]} | {nombres_par[torque_case]}"
            else:
                st.session_state.datos_ref['etiqueta'] = f"{modelos_maquina[machine_type][model_id]} | {tipo_carga} ({potencia_carga} kVA, FP {fp_carga})"
                st.session_state.datos_ref['potencia_carga'] = potencia_carga
                st.session_state.datos_ref['fp_carga'] = fp_carga
                st.session_state.datos_ref['model_id'] = model_id
    with col_ref2:
        if st.button("🗑️ Limpiar Referencia", use_container_width=True, disabled=('datos_ref' not in st.session_state)):
            del st.session_state['datos_ref']
            st.rerun()
    with col_ref3:
        if 'datos_ref' in st.session_state:
            st.success(f"**Referencia activa:** {st.session_state.datos_ref.get('etiqueta', 'Escenario guardado')}")
        else:
            st.caption("💡 Puedes fijar una simulación como referencia para superponer sus curvas y comparar KPIs con el siguiente escenario que ejecutes.")

    # Verificamos si hay una referencia compatible con el tipo de máquina actual
    ref_compatible = ('datos_ref' in st.session_state) and (st.session_state.datos_ref.get('tipo') == tipo_sim)
    datos_ref = st.session_state.datos_ref if ref_compatible else None

    # --- CREACIÓN DE PESTAÑAS ---
    tab_kpi, tab_graficas, tab_animacion, tab_datos = st.tabs([
        "📈 Resumen del Evento", "📊 Gráficas Detalladas", "🎬 Análisis Dinámico", "💾 Exportar Datos"
    ])

    # ==========================================
    # PESTAÑA 1: KPIs (Resumen del Evento + Deltas Multiescenario)
    # ==========================================
    with tab_kpi:
        st.markdown("### Indicadores Clave del Transitorio")
        col1, col2, col3, col4 = st.columns(4)
        
        if tipo_sim == 'IM':
            # --- KPIs para Motor de Inducción ---
            Te_max = np.max(Te)
            I_arranque = np.max(np.abs(idq[0:2, :])) 
            wr_fin = wr[-1]
            eff_fin = pwr[4, -1] * 100

            if datos_ref is not None:
                d_Te = f"{Te_max - np.max(datos_ref['Te']):.2f} Nm"
                d_I = f"{I_arranque - np.max(np.abs(datos_ref['idq'][0:2, :])):.2f} A"
                d_wr = f"{wr_fin - datos_ref['wr'][-1]:.2f} rad/s"
                d_eff = f"{eff_fin - (datos_ref['pwr'][4, -1] * 100):.1f} %"
            else:
                d_Te = d_I = d_wr = d_eff = None

            col1.metric("Par Máximo Transitorio", f"{Te_max:.2f} Nm", delta=d_Te)
            col2.metric("Corriente Pico (Estátor)", f"{I_arranque:.2f} A", delta=d_I, delta_color="inverse")
            col3.metric("Velocidad Final", f"{wr_fin:.2f} rad/s", delta=d_wr)
            col4.metric("Eficiencia Final", f"{eff_fin:.1f} %", delta=d_eff)
            
        else:
            # --- KPIs para Transformador ---
            def calcular_kpis_tx(d_tx, m_id, p_carga, fp_c):
                t_vec = d_tx['t_plot']
                i_in = np.max(np.abs(d_tx['i_prim']))
                f_max = np.max(np.abs(d_tx['flujo']))
                idx_c = -int(0.0166 / (t_vec[1] - t_vec[0])) if len(t_vec) > 100 else -len(t_vec)
                v_rms_s = np.std(d_tx['v_sec'][idx_c:]) * np.sqrt(2)
                
                # Lee directamente la potencia nominal Pn del modelo (con respaldo por seguridad)
                s_defecto = {'tx_s1': 100000.0, 'tx_s2': 500000.0, 'tx_p1': 30000000.0, 'tx_p2': 100000000.0}.get(m_id, 100000.0)
                S_nom = float(d_tx.get('Pn', s_defecto))
                
                P_out = p_carga * 1000 * fp_c
                ind_c = (p_carga * 1000) / S_nom
                P_fe = 0.005 * S_nom
                P_cu = 0.015 * S_nom * (ind_c ** 2)
                P_in = P_out + P_cu + P_fe
                eff = (P_out / P_in) * 100 if P_in > 0 else 0.0
                eff = min(max(eff, 0.0), 99.8)
                return i_in, f_max, v_rms_s, eff

            I_inrush, Flujo_max, V_sec_rms, eficiencia = calcular_kpis_tx(datos, model_id, potencia_carga, fp_carga)

            if datos_ref is not None:
                I_ref, F_ref, V_ref, eff_ref = calcular_kpis_tx(
                    datos_ref,
                    datos_ref.get('model_id', model_id),
                    datos_ref.get('potencia_carga', potencia_carga),
                    datos_ref.get('fp_carga', fp_carga)
                )
                d_I = f"{I_inrush - I_ref:.2f} A"
                d_F = f"{Flujo_max - F_ref:.4f} Wb"
                d_V = f"{V_sec_rms - V_ref:.2f} V"
                d_eff = f"{eficiencia - eff_ref:.2f} %"
            else:
                d_I = d_F = d_V = d_eff = None

            col1.metric("Corriente Pico Inrush", f"{I_inrush:.2f} A", delta=d_I, delta_color="inverse")
            col2.metric("Flujo Magnético Máx", f"{Flujo_max:.4f} Wb", delta=d_F, delta_color="inverse")
            col3.metric("Tensión Sec. RMS", f"{V_sec_rms:.2f} V", delta=d_V)
            col4.metric("Eficiencia Est.", f"{eficiencia:.2f} %", delta=d_eff)
        
        st.info("💡 Cambia a la pestaña 'Gráficas Detalladas' para analizar las formas de onda con etiquetas numéricas y superposición de escenarios.")

    # ==========================================
    # PESTAÑA 2: GRÁFICAS DETALLADAS (PUNTO 3 Y PUNTO 2)
    # ==========================================
    with tab_graficas:
        st.subheader("📊 Personalización de Visualización Interactiva")
        
        # --- Controles de Anotaciones Numéricas (Punto 3) y Composición (Punto 2) ---
        with st.container(border=True):
            c_cfg1, c_cfg2, c_cfg3, c_cfg4 = st.columns([1.2, 1.2, 1.3, 1.3])
            with c_cfg1:
                ver_extremos = st.checkbox("📍 Etiquetar picos (Máx / Mín)", value=True)
            with c_cfg2:
                ver_final = st.checkbox("🏁 Etiquetar valor final", value=False)
            with c_cfg3:
                superponer_ref = st.checkbox(
                    "🔄 Superponer Referencia", 
                    value=ref_compatible, 
                    disabled=not ref_compatible
                )
            with c_cfg4:
                vista_layout = st.radio(
                    "Disposición de vista:",
                    ["Cuadrícula 2x2", "1 Columna (Expandida)"],
                    horizontal=True,
                    label_visibility="collapsed"
                )

        # Opciones dinámicas según el tipo de máquina
        if tipo_sim == 'IM':
            opciones_graficas = [
                "Ninguna", "Velocidad: ω_r(t)", "Pares: T_e(t) y T_L(t)",
                "Curva Par-Velocidad: T_e(ω_r)", "Tensiones: v_dq(t)",
                "Corrientes Estator: i_sdq(t)", "Corrientes Rotor: i_rdq(t)",
                "Potencias: p(t) y q(t)", "Rendimiento: η(t)"
            ]
        else:
            opciones_graficas = [
                "Ninguna", "Corriente Inrush: i_prim(t)", "Flujo Magnético: φ(t)", 
                "Tensiones: v_prim(t) y v_sec(t)", "Curva Saturación (B-H)"
            ]

        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            g1 = st.selectbox("Posición 1 (Arriba Izquierda)", opciones_graficas, index=1)
            g3 = st.selectbox("Posición 3 (Abajo Izquierda)", opciones_graficas, index=3 if tipo_sim=='TX' else 4)
        with col_sel2:
            g2 = st.selectbox("Posición 2 (Arriba Derecha)", opciones_graficas, index=2)
            g4 = st.selectbox("Posición 4 (Abajo Derecha)", opciones_graficas, index=4 if tipo_sim=='TX' else 6)

        # --- Función Auxiliar para Punto 3: Etiquetas Numéricas en Gráficas ---
        def anotar_puntos_clave(fig, x_vec, y_vec, unidad="", nombre="", color="#1f77b4", mostrar_max_min=True, mostrar_val_final=False):
            if len(x_vec) < 2 or len(y_vec) < 2:
                return
            
            if mostrar_max_min:
                idx_max = int(np.argmax(y_vec))
                x_max, y_max = x_vec[idx_max], y_vec[idx_max]
                fig.add_trace(go.Scatter(
                    x=[x_max], y=[y_max], mode='markers',
                    marker=dict(color=color, size=8, symbol='circle'),
                    showlegend=False, hoverinfo='skip'
                ))
                fig.add_annotation(
                    x=x_max, y=y_max,
                    text=f"<b>Máx {nombre}: {y_max:.2f} {unidad}</b><br>(t={x_max:.3f}s)",
                    showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5, arrowcolor=color,
                    ax=0, ay=-36,
                    bgcolor="rgba(255, 255, 255, 0.88)", bordercolor=color, borderwidth=1,
                    font=dict(size=11, color="#111111")
                )

                idx_min = int(np.argmin(y_vec))
                x_min, y_min = x_vec[idx_min], y_vec[idx_min]
                if abs(y_max - y_min) > 1e-4:
                    fig.add_trace(go.Scatter(
                        x=[x_min], y=[y_min], mode='markers',
                        marker=dict(color=color, size=8, symbol='circle-open'),
                        showlegend=False, hoverinfo='skip'
                    ))
                    fig.add_annotation(
                        x=x_min, y=y_min,
                        text=f"<b>Mín {nombre}: {y_min:.2f} {unidad}</b><br>(t={x_min:.3f}s)",
                        showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5, arrowcolor=color,
                        ax=0, ay=36,
                        bgcolor="rgba(255, 255, 255, 0.88)", bordercolor=color, borderwidth=1,
                        font=dict(size=11, color="#111111")
                    )

            if mostrar_val_final:
                x_fin, y_fin = x_vec[-1], y_vec[-1]
                fig.add_annotation(
                    x=x_fin, y=y_fin,
                    text=f"<b>Final {nombre}: {y_fin:.2f} {unidad}</b>",
                    showarrow=True, arrowhead=1, arrowcolor="#333333",
                    ax=-45, ay=-25,
                    bgcolor="rgba(240, 242, 246, 0.92)", bordercolor="#666666", borderwidth=1,
                    font=dict(size=10, color="#000000")
                )

        # --- Función Principal de Dibujo (Integra Punto 3 y Punto 2) ---
        def dibujar_grafica_plotly(opcion, limite, mostrar_ext=True, mostrar_fin=False, usar_ref=False):
            if opcion == "Ninguna" or limite < 2: return None
            fig = go.Figure()
            t_curr = t_plot[:limite]
            
            # Si hay escenario de referencia activo y compatible, preparamos su vector de tiempo
            d_ref = datos_ref if (usar_ref and datos_ref is not None) else None
            if d_ref is not None:
                lim_ref = min(limite, len(d_ref['t_plot']))
                t_ref = d_ref['t_plot'][:lim_ref]

            # --- Gráficas del Motor ---
            if opcion == "Velocidad: ω_r(t)":
                y_val = datos['wr'][:limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_val, mode='lines', name='ω_r (Actual)', line=dict(color='#1f77b4')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['wr'][:lim_ref], mode='lines', name='ω_r (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_val, "rad/s", "ω_r", "#1f77b4", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Velocidad del Rotor", xaxis_title="Tiempo [s]", yaxis_title="ω_r [rad/s]")
                
            elif opcion == "Pares: T_e(t) y T_L(t)":
                y_te = datos['Te'][:limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_te, mode='lines', name='Par Electromagnético (Te)', line=dict(color='#1f77b4')))
                fig.add_trace(go.Scatter(x=t_curr, y=datos['TL_vec'][:limite], mode='lines', name='Par de Carga (TL)', line=dict(color='#ff7f0e', dash='dash')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['Te'][:lim_ref], mode='lines', name='Te (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_te, "Nm", "Te", "#1f77b4", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Pares Mecánicos", xaxis_title="Tiempo [s]", yaxis_title="Par [Nm]")

            elif opcion == "Curva Par-Velocidad: T_e(ω_r)":
                fig.add_trace(go.Scatter(x=datos['wr'][:limite], y=datos['Te'][:limite], mode='lines', name='Curva Te-wr (Actual)', line=dict(color='#1f77b4')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=d_ref['wr'][:lim_ref], y=d_ref['Te'][:lim_ref], mode='lines', name='Curva Te-wr (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, datos['wr'][:limite], datos['Te'][:limite], "Nm", "Te", "#1f77b4", mostrar_ext, False)
                fig.update_layout(title="Curva Par-Velocidad", xaxis_title="Velocidad ω_r [rad/s]", yaxis_title="Par T_e [Nm]")

            elif opcion == "Tensiones: v_dq(t)":
                y_vq = datos['vdq'][0, :limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_vq, mode='lines', name='v_qs', line=dict(color='#1f77b4')))
                fig.add_trace(go.Scatter(x=t_curr, y=datos['vdq'][1, :limite], mode='lines', name='v_ds', line=dict(color='#ff7f0e')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['vdq'][0, :lim_ref], mode='lines', name='v_qs (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_vq, "V", "v_qs", "#1f77b4", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Tensiones Estátor (Ejes dq)", xaxis_title="Tiempo [s]", yaxis_title="Tensión [V]")

            elif opcion == "Corrientes Estator: i_sdq(t)":
                y_iqs = datos['idq'][0, :limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_iqs, mode='lines', name='i_qs', line=dict(color='#1f77b4')))
                fig.add_trace(go.Scatter(x=t_curr, y=datos['idq'][1, :limite], mode='lines', name='i_ds', line=dict(color='#ff7f0e')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['idq'][0, :lim_ref], mode='lines', name='i_qs (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_iqs, "A", "i_qs", "#1f77b4", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Corrientes Estátor (Ejes dq)", xaxis_title="Tiempo [s]", yaxis_title="Corriente [A]")

            elif opcion == "Corrientes Rotor: i_rdq(t)":
                y_iqr = datos['idq'][2, :limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_iqr, mode='lines', name='i_qr', line=dict(color='#1f77b4')))
                fig.add_trace(go.Scatter(x=t_curr, y=datos['idq'][3, :limite], mode='lines', name='i_dr', line=dict(color='#ff7f0e')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['idq'][2, :lim_ref], mode='lines', name='i_qr (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_iqr, "A", "i_qr", "#1f77b4", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Corrientes Rotor (Ejes dq)", xaxis_title="Tiempo [s]", yaxis_title="Corriente [A]")

            elif opcion == "Potencias: p(t) y q(t)":
                y_p = datos['pwr'][0, :limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_p, mode='lines', name='Potencia Activa (P)', line=dict(color='#1f77b4')))
                fig.add_trace(go.Scatter(x=t_curr, y=datos['pwr'][1, :limite], mode='lines', name='Potencia Reactiva (Q)', line=dict(color='#ff7f0e')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['pwr'][0, :lim_ref], mode='lines', name='P (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_p, "W", "P", "#1f77b4", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Potencias", xaxis_title="Tiempo [s]", yaxis_title="P [W] / Q [VAR]")

            elif opcion == "Rendimiento: η(t)":
                y_eff = datos['pwr'][4, :limite] * 100
                fig.add_trace(go.Scatter(x=t_curr, y=y_eff, mode='lines', name='Eficiencia (Actual)', line=dict(color='#2ca02c')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['pwr'][4, :lim_ref]*100, mode='lines', name='Eficiencia (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_eff, "%", "η", "#2ca02c", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Rendimiento del Motor", xaxis_title="Tiempo [s]", yaxis_title="Eficiencia [%]")

            # --- Gráficas del Transformador ---
            elif opcion == "Corriente Inrush: i_prim(t)":
                y_ip = datos['i_prim'][:limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_ip, mode='lines', name='i_prim (Actual)', line=dict(color='#d62728')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['i_prim'][:lim_ref], mode='lines', name='i_prim (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_ip, "A", "Inrush", "#d62728", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Corriente de Magnetización (Inrush)", xaxis_title="Tiempo [s]", yaxis_title="Corriente [A]")
                
            elif opcion == "Flujo Magnético: φ(t)":
                y_fl = datos['flujo'][:limite]
                fig.add_trace(go.Scatter(x=t_curr, y=y_fl, mode='lines', name='φ (Actual)', line=dict(color='#2ca02c')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['flujo'][:lim_ref], mode='lines', name='φ (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_fl, "Wb", "φ", "#2ca02c", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Flujo en el Núcleo", xaxis_title="Tiempo [s]", yaxis_title="Flujo [Wb]")
                
            elif opcion == "Tensiones: v_prim(t) y v_sec(t)":
                y_vs = datos['v_sec'][:limite]
                fig.add_trace(go.Scatter(x=t_curr, y=datos['v_prim'][:limite], mode='lines', name='Primario', line=dict(color='#1f77b4')))
                fig.add_trace(go.Scatter(x=t_curr, y=y_vs, mode='lines', name='Secundario (Actual)', line=dict(color='#ff7f0e', dash='dash')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=t_ref, y=d_ref['v_sec'][:lim_ref], mode='lines', name='Secundario (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, t_curr, y_vs, "V", "V_sec", "#ff7f0e", mostrar_ext, mostrar_fin)
                fig.update_layout(title="Tensiones", xaxis_title="Tiempo [s]", yaxis_title="Tensión [V]")
                
            elif opcion == "Curva Saturación (B-H)":
                fig.add_trace(go.Scatter(x=datos['i_prim'][:limite], y=datos['flujo'][:limite], mode='lines', name='Curva B-H (Actual)', line=dict(color='#9467bd')))
                if d_ref is not None:
                    fig.add_trace(go.Scatter(x=d_ref['i_prim'][:lim_ref], y=d_ref['flujo'][:lim_ref], mode='lines', name='Curva B-H (Ref)', line=dict(color='#7f7f7f', dash='dot')))
                anotar_puntos_clave(fig, datos['i_prim'][:limite], datos['flujo'][:limite], "Wb", "B", "#9467bd", mostrar_ext, False)
                fig.update_layout(title="Histéresis / Saturación Magnética", xaxis_title="Corriente (H) [A]", yaxis_title="Flujo (B) [Wb]")

            altura = 440 if vista_layout == "1 Columna (Expandida)" else 360
            fig.update_layout(margin=dict(l=20, r=20, t=45, b=20), height=altura, hovermode="x unified")
            return fig

        # --- Renderizado según la Composición elegida (Punto 2) ---
        idx_limite_fijo = total_frames
        if vista_layout == "Cuadrícula 2x2":
            col_graf1, col_graf2 = st.columns(2)
            with col_graf1:
                if g1 != "Ninguna": 
                    fig1 = dibujar_grafica_plotly(g1, idx_limite_fijo, ver_extremos, ver_final, superponer_ref)
                    if fig1: st.plotly_chart(fig1, use_container_width=True, key="graf_fija_1")
                if g3 != "Ninguna": 
                    fig3 = dibujar_grafica_plotly(g3, idx_limite_fijo, ver_extremos, ver_final, superponer_ref)
                    if fig3: st.plotly_chart(fig3, use_container_width=True, key="graf_fija_3")
            with col_graf2:
                if g2 != "Ninguna": 
                    fig2 = dibujar_grafica_plotly(g2, idx_limite_fijo, ver_extremos, ver_final, superponer_ref)
                    if fig2: st.plotly_chart(fig2, use_container_width=True, key="graf_fija_2")
                if g4 != "Ninguna": 
                    fig4 = dibujar_grafica_plotly(g4, idx_limite_fijo, ver_extremos, ver_final, superponer_ref)
                    if fig4: st.plotly_chart(fig4, use_container_width=True, key="graf_fija_4")
        else:
            for idx_g, g_sel in enumerate([g1, g2, g3, g4], start=1):
                if g_sel != "Ninguna":
                    fig_exp = dibujar_grafica_plotly(g_sel, idx_limite_fijo, ver_extremos, ver_final, superponer_ref)
                    if fig_exp: st.plotly_chart(fig_exp, use_container_width=True, key=f"graf_exp_{idx_g}")
                
    # ==========================================
    # PESTAÑA 3: ANIMACIÓN Y ANÁLISIS DINÁMICO
    # ==========================================
    with tab_animacion:
        st.subheader("🎬 Visualización del Transitorio Animado")
        st.write("Controla el avance temporal para observar la evolución de las variables dinámicas.")
        
        modo_animado = st.checkbox("Activar panel de animación (Play/Pause)")
        
        if 'playing' not in st.session_state: st.session_state.playing = False
        if 'frame' not in st.session_state: st.session_state.frame = 1

        if modo_animado:
            col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 2])
            with col_ctrl1:
                if st.button("▶️ Play / ⏸️ Pause", use_container_width=True, key="btn_play"):
                    st.session_state.playing = not st.session_state.playing
            with col_ctrl2:
                if st.button("🔄 Reiniciar", use_container_width=True, key="btn_reiniciar"):
                    st.session_state.frame = 1
                    st.session_state.playing = False
            with col_ctrl3:
                velocidad = st.slider("Velocidad (puntos/frame)", 5, 200, 50, key="slider_vel")
                
            st.session_state.frame = st.slider(
                "⏱️ Progreso Temporal (Fotograma / Instancia de Simulación)", 
                1, 
                total_frames, 
                st.session_state.frame, 
                label_visibility="visible", 
                key="slider_progreso"
            )
            idx_limite_anim = st.session_state.frame
            
            # --- Renderizado de gráficas animadas ---
            col_anim1, col_anim2 = st.columns(2)
            with col_anim1:
                if g1 != "Ninguna": 
                    fig_a1 = dibujar_grafica_plotly(g1, idx_limite_anim, ver_extremos, False, superponer_ref)
                    if fig_a1: st.plotly_chart(fig_a1, use_container_width=True, key="anim_g1")
                if g3 != "Ninguna": 
                    fig_a3 = dibujar_grafica_plotly(g3, idx_limite_anim, ver_extremos, False, superponer_ref)
                    if fig_a3: st.plotly_chart(fig_a3, use_container_width=True, key="anim_g3")
            with col_anim2:
                if g2 != "Ninguna": 
                    fig_a2 = dibujar_grafica_plotly(g2, idx_limite_anim, ver_extremos, False, superponer_ref)
                    if fig_a2: st.plotly_chart(fig_a2, use_container_width=True, key="anim_g2")
                if g4 != "Ninguna": 
                    fig_a4 = dibujar_grafica_plotly(g4, idx_limite_anim, ver_extremos, False, superponer_ref)
                    if fig_a4: st.plotly_chart(fig_a4, use_container_width=True, key="anim_g4")

        # Motor de la animación
        if modo_animado and st.session_state.playing:
            if st.session_state.frame < total_frames:
                st.session_state.frame += velocidad
                if st.session_state.frame > total_frames:
                    st.session_state.frame = total_frames
                time.sleep(0.01)
                st.rerun()
            else:
                st.session_state.playing = False
                st.rerun()

    # ==========================================
    # PESTAÑA 4: EXPORTACIÓN DE DATOS (CSV)
    # ==========================================
    with tab_datos:
        st.subheader("💾 Exportar Telemetría de la Simulación")
        st.write("Descarga los resultados de la simulación actual en formato CSV.")
        
        if tipo_sim == 'IM':
            df_export = pd.DataFrame({
                'Tiempo (s)': t_plot,
                'Velocidad (rad/s)': wr,
                'Par Electromagnético (Nm)': Te,
                'Par de Carga (Nm)': TL_vec,
                'Corriente Estátor i_sd (A)': idq[0, :],
                'Corriente Estátor i_sq (A)': idq[1, :]
            })
        else:
            df_export = pd.DataFrame({
                'Tiempo (s)': t_plot,
                'Tensión Primaria (V)': v_prim,
                'Tensión Secundaria (V)': v_sec,
                'Corriente Primaria Inrush (A)': i_prim,
                'Flujo Magnético (Wb)': flujo
            })
        
        st.dataframe(df_export.head(10), use_container_width=True)
        csv = df_export.to_csv(index=False, sep=';').encode('utf-8-sig')
        st.download_button(
            label="📥 Descargar datos en CSV",
            data=csv,
            file_name=f"simulacion_{tipo_sim.lower()}.csv",
            mime='text/csv',
        )