"""Panel de resultados de WebGuard IA (prueba sintética)."""
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
ARCHIVO = BASE / 'resultados' / 'comparacion_ia_reglas.csv'

st.set_page_config(page_title='WebGuard IA', page_icon='🛡️', layout='wide')
st.title('🛡️ WebGuard IA')
st.caption('Prototipo académico | Comparación de reglas fijas e inteligencia artificial')
st.warning('Datos sintéticos de demostración. Los resultados no prueban eficacia en sistemas reales.', icon='⚠️')

if not ARCHIVO.exists():
    st.error('No se encontró resultados/comparacion_ia_reglas.csv')
    st.code('py main_paso2.py', language='powershell')
    st.stop()

@st.cache_data

def cargar_csv(ruta, modificado):
    return pd.read_csv(ruta, dtype={'ip': str, 'ruta': str, 'estado': str, 'etiqueta_real': str})

df = cargar_csv(ARCHIVO, ARCHIVO.stat().st_mtime)
requeridas = {'id','fecha_hora','ip','estado','etiqueta_real','alerta_reglas','alerta_ia'}
faltantes = requeridas - set(df.columns)
if faltantes:
    st.error('Faltan columnas en el CSV: ' + ', '.join(sorted(faltantes)))
    st.stop()

for columna in ['alerta_reglas', 'alerta_ia']:
    df[columna] = pd.to_numeric(df[columna], errors='coerce').fillna(0).astype(int)

def calcular(filas, pred):
    real = filas['etiqueta_real'].eq('sospechoso')
    alerta = filas[pred].eq(1)
    vp = int((real & alerta).sum())
    fp = int((~real & alerta).sum())
    fn = int((real & ~alerta).sum())
    vn = int((~real & ~alerta).sum())
    return {'VP': vp, 'FP': fp, 'FN': fn, 'VN': vn,
            'Precisión (%)': 100 * vp / (vp + fp) if vp + fp else 0,
            'Sensibilidad (%)': 100 * vp / (vp + fn) if vp + fn else 0}

reglas = calcular(df, 'alerta_reglas')
ia = calcular(df, 'alerta_ia')

st.subheader('Resumen general')
a, b, c, d = st.columns(4)
a.metric('Registros analizados', len(df))
b.metric('Eventos sospechosos etiquetados', int(df['etiqueta_real'].eq('sospechoso').sum()))
c.metric('Detectados por reglas (VP)', reglas['VP'])
d.metric('Detectados por IA (VP)', ia['VP'])

st.subheader('Comparación de los detectores')
comparacion = pd.DataFrame([
    {'Método': 'Reglas fijas', **reglas},
    {'Método': 'Random Forest (IA)', **ia},
]).set_index('Método')
st.dataframe(comparacion.style.format({'Precisión (%)':'{:.2f}', 'Sensibilidad (%)':'{:.2f}'}), use_container_width=True)
izq, der = st.columns(2)
with izq:
    st.markdown('**Precisión y sensibilidad (%)**')
    st.bar_chart(comparacion[['Precisión (%)', 'Sensibilidad (%)']])
with der:
    st.markdown('**Resultados de clasificación (cantidad)**')
    st.bar_chart(comparacion[['VP', 'FP', 'FN', 'VN']])

st.subheader('Explorador de registros')
f1, f2, f3 = st.columns(3)
with f1:
    etiqueta = st.selectbox('Tipo de evento', ['Todos', 'normal', 'sospechoso'])
with f2:
    filtro = st.selectbox('Mostrar alertas', ['Todos', 'Solo reglas', 'Solo IA', 'Ambos métodos', 'Ningún método'])
with f3:
    buscar_ip = st.text_input('Buscar dirección IP', placeholder='Ej.: 198.51.100')

vista = df.copy()
if etiqueta != 'Todos':
    vista = vista[vista['etiqueta_real'].eq(etiqueta)]
if filtro == 'Solo reglas':
    vista = vista[vista['alerta_reglas'].eq(1)]
elif filtro == 'Solo IA':
    vista = vista[vista['alerta_ia'].eq(1)]
elif filtro == 'Ambos métodos':
    vista = vista[vista['alerta_reglas'].eq(1) & vista['alerta_ia'].eq(1)]
elif filtro == 'Ningún método':
    vista = vista[vista['alerta_reglas'].eq(0) & vista['alerta_ia'].eq(0)]
if buscar_ip.strip():
    vista = vista[vista['ip'].str.contains(buscar_ip.strip(), regex=False, na=False)]
st.write(f'Mostrando **{len(vista)}** de **{len(df)}** registros')
preferidas = ['id', 'fecha_hora', 'ip', 'ruta', 'estado', 'etiqueta_real', 'alerta_reglas', 'alerta_ia', 'fallos_60s', 'fallos_15min']
st.dataframe(vista[[c for c in preferidas if c in vista.columns]], use_container_width=True, hide_index=True)
st.download_button('Descargar registros filtrados (CSV)', data=vista.to_csv(index=False).encode('utf-8-sig'), file_name='webguard_registros_filtrados.csv', mime='text/csv')

with st.expander('Cómo interpretar las métricas'):
    st.markdown('**VP:** ataque detectado. **FP:** evento normal marcado como ataque. **FN:** ataque no detectado. **VN:** evento normal correctamente descartado.  \\n**Precisión:** VP / (VP + FP). **Sensibilidad:** VP / (VP + FN).')
    st.info('La precisión de 100 % no significa que el detector encuentre todos los ataques. La sensibilidad indica qué proporción de ataques identificó.')

st.caption('Fuente: resultados/comparacion_ia_reglas.csv, generado por main_paso2.py. Actualiza el navegador después de volver a ejecutar la comparación.')
