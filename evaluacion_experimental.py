"""WebGuard IA | Paso 5: 30 pruebas sinteticas reproducibles."""
from pathlib import Path
from datetime import datetime, timedelta
import csv
import random
import statistics
import time

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from src.detector_reglas import analizar_registros
from src.detector_ia import CAMPOS, extraer_variables, metricas

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "resultados" / "experimento_paso5"
MODELO = BASE / "resultados" / "modelo_random_forest.joblib"
SEMILLAS = range(2027, 2057)  # 30 pruebas
COLUMNAS = ["id", "fecha_hora", "ip", "ruta", "estado", "etiqueta_real"]


def generar_prueba(semilla):
    rng = random.Random(semilla)
    inicio = datetime(2026, 11, 1, 8, 0)
    filas = []

    def agregar(ip, segundo, estado, etiqueta):
        filas.append({
            "id": 0,
            "fecha_hora": (inicio + timedelta(seconds=segundo)).strftime("%Y-%m-%d %H:%M:%S"),
            "ip": ip, "ruta": "/login", "estado": estado,
            "etiqueta_real": etiqueta
        })

    # Usuarios normales: trafico de fondo y equivocaciones ocasionales.
    for usuario in range(20):
        ip = f"192.0.2.{usuario + 1}"
        for intento in range(rng.randint(3, 7)):
            t = usuario * 1200 + intento * rng.randint(95, 220)
            estado = "fallido" if rng.random() < 0.22 else "exitoso"
            agregar(ip, t, estado, "normal")

    # Usuarios legitimos con errores consecutivos y recuperacion.
    for usuario in range(3):
        ip = f"198.51.100.{usuario + 30}"
        t = 26000 + usuario * 1700
        for intento in range(rng.randint(2, 6)):
            agregar(ip, t + intento * rng.randint(8, 30), "fallido", "normal")
        agregar(ip, t + 240, "exitoso", "normal")

    # Patrones sospechosos: rafagas y secuencias lentas.
    for grupo in range(4):
        ip = f"203.0.113.{grupo + 10}"
        t = 33000 + grupo * 2200
        lento = grupo % 2 == 1
        cantidad = rng.randint(8, 16)
        intervalo = rng.randint(85, 155) if lento else rng.randint(3, 10)
        for intento in range(cantidad):
            agregar(ip, t + intento * intervalo, "fallido", "sospechoso")

    filas.sort(key=lambda f: (f["fecha_hora"], f["ip"]))
    for i, fila in enumerate(filas, 1):
        fila["id"] = i
    return filas


def guardar_csv(ruta, filas, columnas):
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=columnas)
        writer.writeheader()
        writer.writerows(filas)


def ejecutar():
    if not MODELO.exists():
        raise SystemExit("Falta el modelo. Primero ejecuta: py main_paso2.py")
    SALIDA.mkdir(parents=True, exist_ok=True)
    modelo = joblib.load(MODELO)  # Solo abrir modelos generados por ti, localmente.
    resumen = []

    for numero, semilla in enumerate(SEMILLAS, 1):
        registros = generar_prueba(semilla)
        archivo = SALIDA / f"prueba_{numero:02d}.csv"
        guardar_csv(archivo, registros, COLUMNAS)

        inicio_reglas = time.perf_counter()
        reglas = analizar_registros(archivo)
        ms_reglas = (time.perf_counter() - inicio_reglas) * 1000

        inicio_ia = time.perf_counter()
        variables = extraer_variables(registros)
        predicciones = modelo.predict([[f[c] for c in CAMPOS] for f in variables])
        ms_ia = (time.perf_counter() - inicio_ia) * 1000

        alertas_reglas = {str(f["id"]): int(f["alerta_reglas"]) for f in reglas}
        evaluados = []
        for fila, pred in zip(variables, predicciones):
            evaluados.append({
                **fila,
                "alerta_reglas": alertas_reglas[str(fila["id"])],
                "alerta_ia": int(pred)
            })
        for nombre, campo, duracion in [
            ("Reglas fijas", "alerta_reglas", ms_reglas),
            ("Random Forest", "alerta_ia", ms_ia)
        ]:
            m = metricas(evaluados, campo)
            resumen.append({
                "prueba": numero, "semilla": semilla, "metodo": nombre,
                "eventos": len(registros), "sospechosos": sum(
                    f["etiqueta_real"] == "sospechoso" for f in registros
                ),
                **m, "tiempo_ms_lote": round(duracion, 4)
            })
        print(f"Prueba {numero:02d}/30 completada")

    detalle = pd.DataFrame(resumen)
    detalle.to_csv(SALIDA / "resultados_30_pruebas.csv", index=False, encoding="utf-8-sig")
    promedios = detalle.groupby("metodo", as_index=False)[
        ["precision", "sensibilidad", "FP", "FN", "tiempo_ms_lote"]
    ].mean()
    promedios.to_csv(SALIDA / "promedios.csv", index=False, encoding="utf-8-sig")

    for metrica, nombre in [("precision", "precision"), ("sensibilidad", "sensibilidad")]:
        fig, ax = plt.subplots(figsize=(7, 4))
        valores = promedios.set_index("metodo")[metrica] * 100
        ax.bar(valores.index, valores.values)
        ax.set_ylabel("Porcentaje (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"Promedio de {nombre} en 30 pruebas")
        for i, v in enumerate(valores.values):
            ax.text(i, min(v + 2, 98), f"{v:.1f}%", ha="center")
        fig.tight_layout()
        fig.savefig(SALIDA / f"grafica_{nombre}.png", dpi=160)
        plt.close(fig)

    print("\n=== WEBGUARD IA | 30 PRUEBAS SINTETICAS ===")
    for _, fila in promedios.iterrows():
        print(f"{fila['metodo']}: precision={fila['precision']:.2%}, "
              f"sensibilidad={fila['sensibilidad']:.2%}, "
              f"FP promedio={fila['FP']:.2f}, "
              f"tiempo por lote={fila['tiempo_ms_lote']:.2f} ms")
    print(f"\nArchivos guardados en: {SALIDA}")
    print("ADVERTENCIA: son escenarios sinteticos similares a los usados para entrenar.")
    print("No prueban eficacia en trafico real ni independencia completa de escenarios.")


if __name__ == "__main__":
    ejecutar()
