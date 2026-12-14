
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent

entrada = base / "resultados" / "experimento_paso12" / "predicciones_openssh.csv"
salida = base / "resultados" / "experimento_paso12" / "resumen_por_ip.csv"

df = pd.read_csv(entrada)

resumen = df.groupby("ip").agg(
    eventos=("id", "count"),
    alertas=("alerta_ia", "sum"),
    puntuacion_promedio=("probabilidad_sospechosa", "mean"),
    puntuacion_maxima=("probabilidad_sospechosa", "max")
).reset_index()

resumen["porcentaje_alertas"] = (
    resumen["alertas"] / resumen["eventos"] * 100
)

resumen = resumen.sort_values(
    by="eventos",
    ascending=False
)

resumen.to_csv(salida, index=False, encoding="utf-8-sig")

print("RESUMEN DE ACTIVIDAD POR IP")
print("Direcciones IP:", len(resumen))

print("\n10 DIRECCIONES CON MAS EVENTOS")
print(resumen.head(10).to_string(index=False))

print("\nARCHIVO GENERADO:", salida.name)
