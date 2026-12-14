"""Paso 4: simulador interactivo, exclusivamente con eventos sinteticos."""
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.detector_reglas import analizar_registros
from src.detector_ia import CAMPOS, extraer_variables, metricas

BASE = Path(__file__).resolve().parents[1]
MODELO = BASE / 'resultados' / 'modelo_random_forest.joblib'
ARCHIVO = BASE / 'resultados' / 'simulacion_paso4.csv'
CAMPOS_CSV = ['id', 'fecha_hora', 'ip', 'ruta', 'estado', 'etiqueta_real']

st.set_page_config(page_title='Simulador | WebGuard IA', page_icon='🧪', layout='wide')
st.title('🧪 Simulador de eventos web')
st.info('Simulacion local: NO realiza solicitudes a sitios, servidores ni direcciones IP reales.')
st.caption('Los eventos y etiquetas se crean artificialmente. Este ejercicio NO constituye una validacion en trafico real.')

if not MODELO.exists():
    st.error('Falta resultados/modelo_random_forest.joblib. Primero ejecuta: py main_paso2.py')
    st.stop()


def crear_escenario(tipo, cantidad, semilla):
    rng = random.Random(semilla)
    base = datetime(2026, 10, 16, 12, 0)
    eventos = []
    def agregar(ip, segundos, estado, etiqueta):
        eventos.append({
            'id': len(eventos) + 1,
            'fecha_hora': (base + timedelta(seconds=segundos)).strftime('%Y-%m-%d %H:%M:%S'),
            'ip': ip, 'ruta': '/login', 'estado': estado, 'etiqueta_real': etiqueta
        })
    # Fondo de actividad legitima en todas las simulaciones.
    for i in range(cantidad):
        agregar(f'192.0.2.{1 + i % 40}', i * 180,
                'fallido' if i % 9 == 0 else 'exitoso', 'normal')
    if tipo == 'Actividad normal':
        pass
    elif tipo == 'Errores de contraseña':
        for j in range(4):
            agregar('198.51.100.40', 40000 + j * 65, 'fallido', 'normal')
        agregar('198.51.100.40', 40280, 'exitoso', 'normal')
    elif tipo == 'Fuerza bruta simulada':
        for j in range(12):
            agregar('198.51.100.10', 40000 + j * 5, 'fallido', 'sospechoso')
    elif tipo == 'Ataque lento simulado':
        for j in range(12):
            agregar('203.0.113.90', 40000 + j * 110, 'fallido', 'sospechoso')
    elif tipo == 'Escenarios combinados':
        for j in range(12):
            agregar('198.51.100.10', 40000 + j * 5, 'fallido', 'sospechoso')
            agregar('203.0.113.90', 43000 + j * 110, 'fallido', 'sospechoso')
        for j in range(4):
            agregar('198.51.100.40', 47000 + j * 65, 'fallido', 'normal')
        agregar('198.51.100.40', 47280, 'exitoso', 'normal')
    eventos.sort(key=lambda e: e['fecha_hora'])
    for i, e in enumerate(eventos, 1):
        e['id'] = i
    return eventos


def evaluar(eventos):
    ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVO.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS_CSV)
        escritor.writeheader()
        escritor.writerows(eventos)
    reglas = analizar_registros(ARCHIVO)
    caracteristicas = extraer_variables(eventos)
    modelo = joblib.load(MODELO)  # Cargar solo un modelo generado localmente por este proyecto.
    predicciones = modelo.predict([[r[c] for c in CAMPOS] for r in caracteristicas])
    por_id = {str(r['id']): r['alerta_reglas'] for r in reglas}
    salida = []
    for r, pred in zip(caracteristicas, predicciones):
        salida.append({**r, 'alerta_reglas': por_id[str(r['id'])], 'alerta_ia': int(pred)})
    return salida

with st.form('simulacion'):
    tipo = st.selectbox('Escenario', ['Escenarios combinados', 'Actividad normal',
                                     'Errores de contraseña', 'Fuerza bruta simulada',
                                     'Ataque lento simulado'])
    cantidad = st.slider('Eventos normales de fondo', min_value=20, max_value=200, value=80, step=20)
    semilla = st.number_input('Semilla reproducible', min_value=1, max_value=99999, value=2027, step=1)
    ejecutar = st.form_submit_button('Generar y analizar escenario', type='primary')

if ejecutar:
    st.session_state['resultado_simulacion'] = evaluar(crear_escenario(tipo, cantidad, int(semilla)))
    st.session_state['tipo_simulacion'] = tipo

if 'resultado_simulacion' in st.session_state:
    filas = st.session_state['resultado_simulacion']
    st.subheader('Resultados: ' + st.session_state['tipo_simulacion'])
    m_reglas = metricas(filas, 'alerta_reglas')
    m_ia = metricas(filas, 'alerta_ia')
    a, b, c = st.columns(3)
    a.metric('Total de eventos', len(filas))
    b.metric('Sospechosos etiquetados', sum(r['etiqueta_real'] == 'sospechoso' for r in filas))
    c.metric('Alertas IA', sum(r['alerta_ia'] for r in filas))
    resumen = pd.DataFrame([
        {'Metodo': 'Reglas fijas', **m_reglas},
        {'Metodo': 'Random Forest', **m_ia},
    ]).set_index('Metodo')
    st.dataframe(resumen.style.format({'precision': '{:.1%}', 'sensibilidad': '{:.1%}'}), use_container_width=True)
    st.bar_chart(resumen[['VP', 'FP', 'FN', 'VN']])
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)
    csv_bytes = pd.DataFrame(filas).to_csv(index=False).encode('utf-8-sig')
    st.download_button('Descargar resultados de simulacion (CSV)', csv_bytes,
                       file_name='webguard_simulacion_paso4.csv', mime='text/csv')
    st.caption('El archivo resultados/simulacion_paso4.csv guarda los eventos del ultimo escenario. '
               'No se modifican los resultados del Paso 2.')
else:
    st.write('Selecciona un escenario y pulsa **Generar y analizar escenario**.')
