"""Panel de resultados de WebGuard IA."""
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent

ARCHIVO = BASE / 'resultados' / 'comparacion_ia_reglas.csv'
OPENSSH = BASE / 'resultados' / 'experimento_paso12' / 'predicciones_openssh.csv'
RESUMEN_IP = BASE / 'resultados' / 'experimento_paso12' / 'resumen_por_ip.csv'

st.set_page_config(
    page_title='WebGuard IA',
    page_icon='🛡️',
    layout='wide'
)

@st.cache_data
def cargar_csv(ruta, modificado):
    return pd.read_csv(ruta)

# NAVEGACIÓN
st.sidebar.title('🛡️ WebGuard IA')
st.sidebar.caption('Panel de navegación')

pagina = st.sidebar.radio(
    'Ir a:',
    [
        'Inicio',
        'Comparación sintética',
        'Evaluación OpenSSH',
        'Análisis por IP'
    ],
    key='pagina'
)

st.title('🛡️ WebGuard IA')
st.caption(
    'Sistema de detección de eventos sospechosos mediante reglas fijas '
    'e inteligencia artificial'
)

st.warning(
    'Los resultados sintéticos y la evaluación externa se presentan por separado. '
    'La evaluación OpenSSH es exploratoria y no representa una medición de precisión.',
    icon='⚠️'
)

# INICIO
if pagina == 'Inicio':
    st.header('Panel principal')
    st.write(
        'Bienvenido al prototipo WebGuard IA. Selecciona una sección '
        'en el menú lateral para consultar los resultados del sistema.'
    )

    a, b, c = st.columns(3)
    a.metric('Secciones de análisis', '3')
    b.metric('Modelo de IA', 'Random Forest')
    c.metric('Fuente externa', 'OpenSSH')

    st.subheader('Secciones disponibles')
    st.markdown(
        '- **Comparación sintética:** compara el detector de reglas fijas '
        'con el modelo de inteligencia artificial.\n'
        '- **Evaluación OpenSSH:** muestra los resultados exploratorios '
        'obtenidos al analizar registros de autenticación SSH.\n'
        '- **Análisis por IP:** resume los eventos y las alertas agrupados '
        'por dirección IP.'
    )
# ANÁLISIS POR IP
elif pagina == 'Análisis por IP':
    st.header('Análisis de actividad por dirección IP')
    st.write(
        'Resumen de eventos, alertas y puntuaciones generadas '
        'por el modelo para cada dirección IP.'
    )

    if not RESUMEN_IP.exists():
        st.error('No se encontró el archivo resumen_por_ip.csv')
    else:
        resumen = cargar_csv(str(RESUMEN_IP), RESUMEN_IP.stat().st_mtime)
        columnas_ip = {
            'ip', 'eventos', 'alertas',
            'puntuacion_promedio', 'puntuacion_maxima',
            'porcentaje_alertas'
        }
        faltantes = columnas_ip - set(resumen.columns)

        if faltantes:
            st.error(
                'Faltan columnas en el resumen: '
                + ', '.join(sorted(faltantes))
            )
        else:
            resumen = resumen.sort_values('eventos', ascending=False)
            a, b = st.columns(2)
            a.metric('Direcciones IP analizadas', len(resumen))
            b.metric('Eventos registrados', int(resumen['eventos'].sum()))

            st.subheader('Principales direcciones IP por eventos')
            top10 = resumen.head(10).copy()
            st.dataframe(
                top10.style.format({
                    'puntuacion_promedio': '{:.4f}',
                    'puntuacion_maxima': '{:.4f}',
                    'porcentaje_alertas': '{:.2f}%'
                }),
                width='stretch',
                hide_index=True
            )

            st.subheader('Eventos por dirección IP')
            grafica = top10[['ip', 'eventos']].set_index('ip')
            st.bar_chart(grafica)

            st.subheader('Porcentaje de alertas por IP')
            grafica_alertas = top10[
                ['ip', 'porcentaje_alertas']
            ].set_index('ip')
            st.bar_chart(grafica_alertas)

            st.download_button(
                'Descargar resumen por IP',
                data=resumen.to_csv(index=False).encode('utf-8-sig'),
                file_name='webguard_resumen_por_ip.csv',
                mime='text/csv'
            )

st.divider()
st.caption(
    'WebGuard IA | Prototipo académico | '
    'Comparación sintética y evaluación exploratoria OpenSSH.'
)
