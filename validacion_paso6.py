"""Paso 6: calibracion de umbral y evaluacion en semillas reservadas."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from evaluacion_experimental import generar_prueba
from src.detector_ia import extraer_variables, CAMPOS

BASE = Path(__file__).resolve().parent
MODELO = BASE / "resultados" / "modelo_random_forest.joblib"
SALIDA = BASE / "resultados" / "experimento_paso6"
SEMILLAS_VALIDACION = range(4100, 4130)
SEMILLAS_PRUEBA = range(5100, 5130)
OBJETIVO_SENSIBILIDAD = 0.85


def construir(semillas, modelo, indice_positivo):
    bloques = []
    for semilla in semillas:
        registros = generar_prueba(semilla)
        variables = extraer_variables(registros)
        if len(variables) != len(registros):
            raise ValueError("Las variables no coinciden con los registros.")
        x = pd.DataFrame(variables)[list(CAMPOS)]
        probabilidades = modelo.predict_proba(x.to_numpy())[:, indice_positivo]
        reales = np.array([1 if r["etiqueta_real"] == "sospechoso" else 0
                           for r in registros], dtype=int)
        if not np.array_equal(
            reales, np.array([1 if r["etiqueta_real"] == "sospechoso" else 0
                              for r in variables], dtype=int)
        ):
            raise ValueError("Orden de etiquetas distinto en variables y registros.")
        bloques.append(pd.DataFrame({
            "semilla": semilla,
            "etiqueta_real": reales,
            "probabilidad_ia": probabilidades
        }))
    return pd.concat(bloques, ignore_index=True)


def evaluar(datos, umbral):
    reales = datos["etiqueta_real"].to_numpy(dtype=int)
    pred = (datos["probabilidad_ia"].to_numpy() >= umbral).astype(int)
    tp = int(((reales == 1) & (pred == 1)).sum())
    fp = int(((reales == 0) & (pred == 1)).sum())
    fn = int(((reales == 1) & (pred == 0)).sum())
    tn = int(((reales == 0) & (pred == 0)).sum())
    return {
        "umbral": float(umbral), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "sensibilidad": tp / (tp + fn) if tp + fn else 0.0,
        "tasa_falsos_positivos": fp / (fp + tn) if fp + tn else 0.0
    }


def main():
    if not MODELO.exists():
        raise SystemExit("No existe el modelo. Ejecuta antes: py main_paso2.py")
    SALIDA.mkdir(parents=True, exist_ok=True)
    modelo = joblib.load(MODELO)  # Abrir solo archivos propios de confianza.
    if not hasattr(modelo, "predict_proba"):
        raise SystemExit("El modelo no ofrece predict_proba.")
    clases = list(modelo.classes_)
    indice = None
    for candidato in (1, "1", "sospechoso"):
        if candidato in clases:
            indice = clases.index(candidato)
            break
    if indice is None:
        raise SystemExit(f"No se identifico la clase positiva: {clases}")

    validacion = construir(SEMILLAS_VALIDACION, modelo, indice)
    prueba = construir(SEMILLAS_PRUEBA, modelo, indice)

    # Elegir el umbral SOLO con validacion. Nunca mirar la prueba para elegirlo.
    opciones = [evaluar(validacion, float(t)) for t in np.round(np.arange(.05, .951, .025), 3)]
    tabla = pd.DataFrame(opciones)
    tabla.to_csv(SALIDA / "umbrales_validacion.csv", index=False, encoding="utf-8-sig")
    factibles = tabla[tabla["sensibilidad"] >= OBJETIVO_SENSIBILIDAD]
    if factibles.empty:
        print("Ningun umbral alcanzo el objetivo en validacion; se conserva 0.50.")
        elegido = .50
    else:
        # Minimizar FP; desempate: mayor precision y mayor umbral.
        mejor = factibles.sort_values(
            ["FP", "precision", "umbral"], ascending=[True, False, False]
        ).iloc[0]
        elegido = float(mejor["umbral"])

    filas = []
    for nombre, umbral in [("Random Forest original", .50),
                            ("Random Forest ajustado", elegido)]:
        filas.append({"metodo": nombre, **evaluar(prueba, umbral)})
    resumen = pd.DataFrame(filas)
    resumen.to_csv(SALIDA / "comparacion_prueba_reservada.csv",
                   index=False, encoding="utf-8-sig")
    prueba.to_csv(SALIDA / "predicciones_prueba_reservada.csv",
                 index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    posiciones = np.arange(len(resumen))
    ancho = .36
    ax.bar(posiciones - ancho / 2, resumen["precision"] * 100,
           width=ancho, label="Precision")
    ax.bar(posiciones + ancho / 2, resumen["sensibilidad"] * 100,
           width=ancho, label="Sensibilidad")
    ax.set_xticks(posiciones, resumen["metodo"])
    ax.set_ylabel("Porcentaje (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Prueba reservada: umbral original vs. ajustado")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SALIDA / "comparacion_umbral.png", dpi=160)
    plt.close(fig)

    print("\n=== PASO 6: VALIDACION Y PRUEBA RESERVADA ===")
    print(f"Umbral elegido SOLO en validacion: {elegido:.3f}")
    print(f"Semillas validacion: 4100-4129 | prueba: 5100-5129")
    for _, fila in resumen.iterrows():
        print(f"{fila['metodo']}: precision={fila['precision']:.2%}, "
              f"sensibilidad={fila['sensibilidad']:.2%}, "
              f"FP={int(fila['FP'])}, FN={int(fila['FN'])}, "
              f"tasa FP={fila['tasa_falsos_positivos']:.2%}")
    print(f"Archivos: {SALIDA}")
    print("IMPORTANTE: semillas reservadas, pero MISMO generador sintetico.")
    print("No equivale a validacion en datos reales o independientes en distribucion.")


if __name__ == "__main__":
    main()
