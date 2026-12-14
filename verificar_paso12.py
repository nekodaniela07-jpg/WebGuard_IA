
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
ruta = base / "resultados" / "experimento_paso12" / "ssh_variables_modelo.csv"

df = pd.read_csv(ruta)

print("VALORES FALTANTES POR COLUMNA")
print(df.isnull().sum())

print("\nTIPOS DE EVENTOS")
print(df["tipo_evento"].value_counts(dropna=False))

print("\nREGISTROS CON VARIABLES FALTANTES")
campos = [
    "fallos_60s",
    "fallos_15min",
    "racha_fallos",
    "segundos_desde_anterior"
]

print(df[df[campos].isnull().any(axis=1)][
    ["linea_original", "timestamp_original", "tipo_evento",
     "ip"] + campos
].to_string(index=False))

print("\nPRIMEROS 10 REGISTROS")
print(df[["linea_original", "timestamp_original", "tipo_evento",
          "ip"] + campos].head(10).to_string(index=False))
