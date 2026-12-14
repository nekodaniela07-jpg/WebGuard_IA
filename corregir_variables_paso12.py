
from pathlib import Path
from datetime import datetime
import pandas as pd

from src.detector_ia import extraer_variables

base = Path(__file__).resolve().parent

entrada = base / "resultados" / "experimento_paso12" / "ssh_eventos_extraidos.csv"

salida = base / "resultados" / "experimento_paso12" / "ssh_variables_modelo_corregido.csv"

df = pd.read_csv(entrada)

# Conservar solamente los intentos fallidos explicitos.
df = df[df["tipo_evento"] == "failed"].copy()

# Eliminar registros sin IP o timestamp.
df = df.dropna(subset=["ip", "timestamp_original"])

registros = []

for _, fila in df.iterrows():
    fecha = datetime.strptime(
    "2000 " + fila["timestamp_original"],
    "%Y %b %d %H:%M:%S"
    )
    

    # El año 2000 es solamente una referencia
    # para calcular intervalos; no es el año real del log.
    fecha_hora = fecha.replace(year=2000)

    registros.append({
        "id": int(fila["linea_original"]),
        "fecha_hora": fecha_hora.strftime("%Y-%m-%d %H:%M:%S"),
        "ip": str(fila["ip"]),
        "ruta": "/login",
        "estado": "fallido",
        "etiqueta_real": "no_disponible"
    })

# Utilizar exactamente la funcion del detector original.
filas = extraer_variables(registros)

resultado = pd.DataFrame(filas)

resultado.to_csv(salida, index=False, encoding="utf-8-sig")

print("RECONSTRUCCION TERMINADA")
print("Registros procesados:", len(resultado))
print("Archivo generado:", salida.name)

print("\nCOMPROBACION DE VARIABLES")
campos = [
    "fallos_60s",
    "fallos_15min",
    "racha_fallos",
    "segundos_desde_anterior"
]

print(resultado[campos].isnull().sum())

print("\nPRIMEROS 5 REGISTROS")
print(resultado[["id", "ip"] + campos].head().to_string(index=False))

print("\nULTIMOS 5 REGISTROS")
print(resultado[["id", "ip"] + campos].tail().to_string(index=False))
