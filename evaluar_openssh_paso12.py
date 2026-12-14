
from pathlib import Path
import pandas as pd
import joblib

base = Path(__file__).resolve().parent

archivo_datos = base / "resultados" / "experimento_paso12" / "ssh_variables_modelo_corregido.csv"

archivo_modelo = base / "resultados" / "modelo_random_forest.joblib"

archivo_salida = base / "resultados" / "experimento_paso12" / "predicciones_openssh.csv"

campos = [
    "fallos_60s",
    "fallos_15min",
    "racha_fallos",
    "segundos_desde_anterior"
]

df = pd.read_csv(archivo_datos)

modelo = joblib.load(archivo_modelo)

X = df[campos]

# Obtener probabilidades de clasificacion sospechosa.
probabilidades = modelo.predict_proba(X)[:, 1]

# Prediccion con el umbral original de 0.50.
df["probabilidad_sospechosa"] = probabilidades
df["alerta_ia"] = (probabilidades >= 0.50).astype(int)

df.to_csv(archivo_salida, index=False, encoding="utf-8-sig")

print("EVALUACION EXTERNA TERMINADA")
print("Modelo utilizado: Random Forest original")
print("Registros evaluados:", len(df))

print("\nRESULTADOS")
print("Alertas generadas:", int(df["alerta_ia"].sum()))
print("Sin alerta:", int((df["alerta_ia"] == 0).sum()))

print("\nPROMEDIO DE PROBABILIDAD SOSPECHOSA:")
print(round(df["probabilidad_sospechosa"].mean() * 100, 2), "%")

print("\nPRIMEROS 10 RESULTADOS")
print(df[[
    "id",
    "ip",
    "fallos_60s",
    "fallos_15min",
    "racha_fallos",
    "segundos_desde_anterior",
    "probabilidad_sospechosa",
    "alerta_ia"
]].head(10).to_string(index=False))

print("\nARCHIVO GENERADO:", archivo_salida.name)
