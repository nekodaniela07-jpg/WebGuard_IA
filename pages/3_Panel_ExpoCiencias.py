"""WebGuard IA - Paso 8: panel visual, sin modificar archivos anteriores."""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluacion_experimental import generar_prueba
from src.detector_ia import extraer_variables, CAMPOS
from src.detector_reglas import analizar_registros

st.set_page_config(page_title="WebGuard IA | ExpoCiencias", page_icon="🛡️", layout="wide")
st.markdown('''<style>
.block-container {max-width: 1250px; padding-top: 2rem;}
h1,h2,h3 {letter-spacing: -.025em;}
[data-testid="stMetric"] {border:1px solid #d9e2ed; border-radius:12px; padding:14px;}
</style>''', unsafe_allow_html=True)
st.title("🛡️ WebGuard IA | Panel de investigación")
st.caption("Paso 8 · Comparación de reglas fijas y Random Forest con registros sintéticos")
st.info("Demostración educativa. No representa detección de ataques reales ni validación en producción.")

modelo_path = ROOT / "resultados" / "modelo_random_forest.joblib"
if not modelo_path.exists():
    st.error("Falta resultados/modelo_random_forest.joblib. Ejecuta primero: python main_paso2.py")
    st.stop()

@st.cache_resource
def cargar_modelo(ruta):
    return joblib.load(ruta)  # Solo modelos propios, creados localmente.

modelo = cargar_modelo(str(modelo_path))
clases = list(modelo.classes_)
indice = next((clases.index(c) for c in (1, "1", "sospechoso") if c in clases), None)
if indice is None:
    st.error(f"No se identificó la clase sospechosa del modelo: {clases}")
    st.stop()

with st.sidebar:
    st.header("Configuración")
    semilla = st.number_input("Semilla reproducible", min_value=0, max_value=999999, value=6200, step=1)
    umbral = st.slider("Umbral ajustado", min_value=0.50, max_value=1.00, value=0.95, step=0.01)
    st.caption("El valor 0.95 se seleccionó en el Paso 6. Si lo cambias, es exploratorio y no una nueva validación.")
    ejecutar = st.button("▶ Ejecutar comparación", type="primary", use_container_width=True)


def calcular_metricas(reales, pred):
    reales, pred = np.asarray(reales, dtype=int), np.asarray(pred, dtype=int)
    tp = int(((reales == 1) & (pred == 1)).sum())
    fp = int(((reales == 0) & (pred == 1)).sum())
    fn = int(((reales == 1) & (pred == 0)).sum())
    tn = int(((reales == 0) & (pred == 0)).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                **{"Precisión (%)": round(100*tp/(tp+fp), 2) if tp+fp else 0,
                   "Sensibilidad (%)": round(100*tp/(tp+fn), 2) if tp+fn else 0,
                   "Tasa FP (%)": round(100*fp/(fp+tn), 2) if fp+tn else 0})

if ejecutar:
    with st.spinner("Analizando registros..."):
        registros = generar_prueba(int(semilla))
        variables = extraer_variables(registros)
        if len(variables) != len(registros):
            st.error("No coincide la cantidad de variables y registros.")
            st.stop()
        x = np.asarray([[fila[c] for c in CAMPOS] for fila in variables])
        probabilidades = modelo.predict_proba(x)[:, indice]
        # Detector de reglas original: conserva la lógica ya implementada.
        import tempfile
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            archivo = Path(tmp) / "registros.csv"
            with archivo.open("w", newline="", encoding="utf-8") as f:
                escritor = csv.DictWriter(f, fieldnames=["id","fecha_hora","ip","ruta","estado","etiqueta_real"])
                escritor.writeheader()
                escritor.writerows(registros)
            salida_reglas = analizar_registros(archivo)
        reglas_por_id = {str(r["id"]): int(r["alerta_reglas"]) for r in salida_reglas}
        if len(reglas_por_id) != len(registros):
            st.error("El detector de reglas devolvió un número distinto de registros.")
            st.stop()
        ids = [str(r["id"]) for r in registros]
        if any(i not in reglas_por_id for i in ids):
            st.error("No se pudieron asociar las alertas de reglas a los registros.")
            st.stop()
        reales = [int(r["etiqueta_real"] == "sospechoso") for r in registros]
        predicciones = {
            "Reglas fijas": [reglas_por_id[i] for i in ids],
            "Random Forest original": (probabilidades >= 0.50).astype(int),
            "Random Forest ajustado": (probabilidades >= umbral).astype(int),
        }
        filas = []
        for metodo, pred in predicciones.items():
            filas.append({"Método": metodo, **calcular_metricas(reales, pred)})
        detalle = pd.DataFrame(registros)
        detalle["Probabilidad IA"] = np.round(probabilidades, 4)
        for metodo, pred in predicciones.items():
            detalle["Alerta: " + metodo] = pred
        st.session_state["paso8_resultados"] = (pd.DataFrame(filas), detalle, int(semilla), float(umbral))

if "paso8_resultados" not in st.session_state:
    st.markdown("### Comienza una simulación")
    st.write("Selecciona una semilla y pulsa **Ejecutar comparación** en el menú lateral.")
    st.stop()

resumen, detalle, semilla_usada, umbral_usado = st.session_state["paso8_resultados"]
st.success(f"Comparación completada · Semilla {semilla_usada} · {len(detalle)} registros · Umbral {umbral_usado:.2f}")
a,b,c,d = st.columns(4)
a.metric("Registros", len(detalle))
b.metric("Sospechosos", int((detalle["etiqueta_real"] == "sospechoso").sum()))
c.metric("FP · IA original", int(resumen.loc[resumen["Método"] == "Random Forest original", "FP"].iloc[0]))
d.metric("FP · IA ajustada", int(resumen.loc[resumen["Método"] == "Random Forest ajustado", "FP"].iloc[0]))

st.subheader("Resultados de los tres métodos")
st.dataframe(resumen, hide_index=True, use_container_width=True)

izq, der = st.columns(2)
with izq:
    st.subheader("Precisión y sensibilidad")
    fig = go.Figure()
    for nombre in ["Precisión (%)", "Sensibilidad (%)"]:
        fig.add_trace(go.Bar(name=nombre, x=resumen["Método"], y=resumen[nombre], text=resumen[nombre], textposition="outside"))
    fig.update_layout(barmode="group", yaxis=dict(title="Porcentaje (%)", range=[0,110]),
                      xaxis=dict(tickangle=0, automargin=True), margin=dict(l=15,r=15,t=20,b=70),
                      legend=dict(orientation="h", y=1.18), height=420)
    st.plotly_chart(fig, use_container_width=True)
with der:
    st.subheader("Errores de detección")
    fig2 = go.Figure()
    for nombre in ["FP", "FN"]:
        fig2.add_trace(go.Bar(name=nombre, x=resumen["Método"], y=resumen[nombre], text=resumen[nombre], textposition="outside"))
    fig2.update_layout(barmode="group", yaxis=dict(title="Cantidad", rangemode="tozero"),
                       xaxis=dict(tickangle=0, automargin=True), margin=dict(l=15,r=15,t=20,b=70),
                       legend=dict(orientation="h", y=1.18), height=420)
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Registros y alertas")
st.dataframe(detalle, hide_index=True, use_container_width=True, height=330)
st.download_button("⬇ Descargar comparación (CSV)", resumen.to_csv(index=False).encode("utf-8-sig"),
                   file_name=f"webguard_comparacion_semilla_{semilla_usada}.csv", mime="text/csv")
st.download_button("⬇ Descargar registros y alertas (CSV)", detalle.to_csv(index=False).encode("utf-8-sig"),
                   file_name=f"webguard_registros_semilla_{semilla_usada}.csv", mime="text/csv")
st.caption("Precisión = TP/(TP+FP). Sensibilidad = TP/(TP+FN). Tasa FP = FP/(FP+TN). Los resultados varían según la semilla.")
