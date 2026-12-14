"""WebGuard IA - Paso 7: comparacion visual de tres detectores.
Copiar en WebGuard_IA/pages/2_Comparador_IA.py.
"""
from pathlib import Path
import sys
import tempfile
import csv

import numpy as np
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluacion_experimental import generar_prueba
from src.detector_reglas import analizar_registros
from src.detector_ia import extraer_variables, CAMPOS

MODELO = ROOT / "resultados" / "modelo_random_forest.joblib"
UMBRAL_ORIGINAL = 0.50
UMBRAL_AJUSTADO = 0.95

st.set_page_config(page_title="Comparador IA - WebGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ WebGuard IA | Paso 7")
st.subheader("Comparación de reglas fijas y Random Forest")
st.caption("Demostración educativa con registros sintéticos. El umbral 0.95 se seleccionó en el Paso 6.")


def calcular(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precisión (%)": round(100 * tp / (tp + fp), 2) if tp + fp else 0.0,
        "Sensibilidad (%)": round(100 * tp / (tp + fn), 2) if tp + fn else 0.0,
        "Tasa FP (%)": round(100 * fp / (fp + tn), 2) if fp + tn else 0.0,
    }


@st.cache_resource
def cargar_modelo():
    # Abrir solo modelos propios, generados localmente.
    return joblib.load(MODELO)


semilla = st.number_input("Semilla para generar una prueba reproducible", min_value=0, max_value=1000000, value=6200, step=1)
st.caption("Prueba una semilla diferente para observar cómo cambian los resultados.")

if not MODELO.exists():
    st.error("No encontré resultados/modelo_random_forest.joblib. Ejecuta primero: py main_paso2.py")
    st.stop()

if st.button("▶ Ejecutar comparación", type="primary"):
    try:
        modelo = cargar_modelo()
        registros = generar_prueba(int(semilla))
        variables = extraer_variables(registros)
        if len(registros) != len(variables):
            raise ValueError("La extracción de variables no conservó todos los registros.")

        # detector_reglas.py del Paso 5 recibe una ruta CSV.
        with tempfile.TemporaryDirectory() as carpeta:
            archivo = Path(carpeta) / "prueba_comparador.csv"
            with archivo.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "fecha_hora", "ip", "ruta", "estado", "etiqueta_real"])
                writer.writeheader()
                writer.writerows(registros)
            salida_reglas = analizar_registros(archivo)

        mapa_reglas = {str(r["id"]): int(r["alerta_reglas"]) for r in salida_reglas}
        x = pd.DataFrame(variables)[list(CAMPOS)].to_numpy()
        clases = list(modelo.classes_)
        indice = next((clases.index(c) for c in (1, "1", "sospechoso") if c in clases), None)
        if indice is None:
            raise ValueError(f"No se reconoce la clase sospechosa en el modelo: {clases}")
        proba = modelo.predict_proba(x)[:, indice]
        y = np.array([int(r["etiqueta_real"] == "sospechoso") for r in registros])
        pred_reglas = np.array([mapa_reglas[str(r["id"])] for r in registros])
        pred_original = (proba >= UMBRAL_ORIGINAL).astype(int)
        pred_ajustado = (proba >= UMBRAL_AJUSTADO).astype(int)

        comparacion = []
        for nombre, pred in [
            ("Reglas fijas", pred_reglas),
            ("Random Forest original", pred_original),
            ("Random Forest ajustado", pred_ajustado),
        ]:
            comparacion.append({"Método": nombre, **calcular(y, pred)})
        tabla = pd.DataFrame(comparacion)
        detalle = pd.DataFrame(registros)
        detalle["Probabilidad IA"] = np.round(proba, 4)
        detalle["Alerta reglas"] = pred_reglas
        detalle["Alerta IA original"] = pred_original
        detalle["Alerta IA ajustada"] = pred_ajustado

        st.session_state["wg7_tabla"] = tabla
        st.session_state["wg7_detalle"] = detalle
        st.session_state["wg7_semilla"] = int(semilla)
    except Exception as exc:
        st.error(f"No se pudo ejecutar la comparación: {exc}")
        st.info("Si aparece un error de compatibilidad, envíame el mensaje completo para adaptar esta página a tus archivos.")

if "wg7_tabla" in st.session_state:
    tabla = st.session_state["wg7_tabla"]
    detalle = st.session_state["wg7_detalle"]
    st.success(f"Comparación completada | Semilla {st.session_state['wg7_semilla']} | {len(detalle)} registros")
    st.subheader("Resultados de los tres métodos")
    st.dataframe(tabla, use_container_width=True, hide_index=True)
    st.subheader("Precisión y sensibilidad")
    st.bar_chart(tabla.set_index("Método")[["Precisión (%)", "Sensibilidad (%)"]])
    st.subheader("Falsos positivos y falsos negativos")
    st.bar_chart(tabla.set_index("Método")[["FP", "FN"]])
    st.subheader("Registros y alertas")
    st.dataframe(detalle, use_container_width=True, hide_index=True)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("⬇ Descargar comparación CSV", tabla.to_csv(index=False).encode("utf-8-sig"), "comparacion_paso7.csv", "text/csv")
    with col2:
        st.download_button("⬇ Descargar registros CSV", detalle.to_csv(index=False).encode("utf-8-sig"), "registros_paso7.csv", "text/csv")
    st.warning("Las tres técnicas se comparan con los mismos eventos sintéticos. La semilla no garantiza independencia del generador usado en entrenamiento. Estos resultados no demuestran eficacia en tráfico real.")
