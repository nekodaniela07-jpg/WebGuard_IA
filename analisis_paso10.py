"""
WebGuard IA - Paso 10: validacion estadistica mediante McNemar.
Ejecutar desde la carpeta raiz WebGuard_IA:
    python analisis_paso10.py

Requiere:
    pandas, numpy, scipy, joblib, scikit-learn
Usa los 30 escenarios ya guardados en resultados/experimento_paso9.
No modifica ni reentrena el modelo.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import binomtest
from src.detector_reglas import analizar_registros
from src.detector_ia import extraer_variables, CAMPOS

RAIZ = Path(__file__).resolve().parent
CARPETA_ENTRADA = RAIZ / "resultados" / "experimento_paso9"
MODELO = RAIZ / "resultados" / "modelo_random_forest.joblib"
SALIDA = RAIZ / "resultados" / "experimento_paso10"
UMBRAL_AJUSTADO = 0.95

def main():
    if not MODELO.exists():
        raise SystemExit(f"No se encontro el modelo: {MODELO}")
    if not CARPETA_ENTRADA.exists():
        raise SystemExit(f"No se encontro la carpeta: {CARPETA_ENTRADA}")

    modelo = joblib.load(MODELO)
    clases = list(modelo.classes_)
    indice = next((clases.index(c) for c in (1, "1", "sospechoso") if c in clases), None)
    if indice is None:
        raise SystemExit(f"No se reconoce la clase positiva: {clases}")

    filas = []
    archivos = sorted(CARPETA_ENTRADA.glob("escenario_*.csv"))
    if len(archivos) != 30:
        raise SystemExit(f"Se esperaban 30 escenarios y se encontraron {len(archivos)}.")

    for archivo in archivos:
        registros = pd.read_csv(archivo).to_dict("records")
        reglas = analizar_registros(archivo)
        variables = extraer_variables(registros)
        mapa = {str(f["id"]): int(f["alerta_reglas"]) for f in reglas}
        pred_reglas = [mapa[str(f["id"])] for f in variables]
        x = np.asarray([[f[c] for c in CAMPOS] for f in variables])
        prob = modelo.predict_proba(x)[:, indice]
        pred_original = (prob >= 0.50).astype(int)
        pred_ajustada = (prob >= UMBRAL_AJUSTADO).astype(int)

        for j, fila in enumerate(variables):
            filas.append({
                "escenario": archivo.stem,
                "id": fila["id"],
                "etiqueta_real": int(fila["etiqueta_real"] == "sospechoso"),
                "reglas_fijas": int(pred_reglas[j]),
                "ia_original": int(pred_original[j]),
                "ia_ajustada": int(pred_ajustada[j]),
            })

    datos = pd.DataFrame(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos.to_csv(SALIDA / "predicciones_paso10.csv", index=False, encoding="utf-8-sig")

    pares = [
        ("Reglas fijas", "reglas_fijas", "IA original", "ia_original"),
        ("Reglas fijas", "reglas_fijas", "IA ajustada", "ia_ajustada"),
        ("IA original", "ia_original", "IA ajustada", "ia_ajustada"),
    ]
    resultados = []
    y = datos["etiqueta_real"].to_numpy()

    for nombre_a, col_a, nombre_b, col_b in pares:
        correcto_a = datos[col_a].to_numpy() == y
        correcto_b = datos[col_b].to_numpy() == y
        a_correcto_b_error = int((correcto_a & ~correcto_b).sum())
        a_error_b_correcto = int((~correcto_a & correcto_b).sum())
        discordantes = a_correcto_b_error + a_error_b_correcto
        p = (binomtest(min(a_correcto_b_error, a_error_b_correcto),
                       n=discordantes, p=0.5, alternative="two-sided").pvalue
             if discordantes else 1.0)
        resultados.append({
            "comparacion": f"{nombre_a} vs {nombre_b}",
            "A_correcto_B_error": a_correcto_b_error,
            "A_error_B_correcto": a_error_b_correcto,
            "pares_discordantes": discordantes,
            "p_valor_exacto": p,
            "alfa": 0.05,
            "significativo_sin_ajuste": p < 0.05,
            "exactitud_A": correcto_a.mean(),
            "exactitud_B": correcto_b.mean(),
        })

    tabla = pd.DataFrame(resultados)
    # Correccion de Holm para las tres comparaciones simultaneas.
    orden = np.argsort(tabla["p_valor_exacto"].to_numpy())
    pvals = tabla["p_valor_exacto"].to_numpy()
    ajustados = np.empty(len(pvals))
    maximo = 0.0
    m = len(pvals)
    for rango, idx in enumerate(orden):
        valor = min(1.0, (m - rango) * pvals[idx])
        maximo = max(maximo, valor)
        ajustados[idx] = maximo
    tabla["p_valor_holm"] = ajustados
    tabla["significativo_holm"] = tabla["p_valor_holm"] < 0.05
    tabla.to_csv(SALIDA / "resultados_mcnemar.csv", index=False, encoding="utf-8-sig")

    resumen = []
    for nombre, col in [("Reglas fijas", "reglas_fijas"),
                        ("IA original", "ia_original"),
                        ("IA ajustada", "ia_ajustada")]:
        pred = datos[col].to_numpy()
        resumen.append({
            "metodo": nombre,
            "eventos": len(datos),
            "aciertos": int((pred == y).sum()),
            "errores": int((pred != y).sum()),
            "exactitud": float((pred == y).mean()),
        })
    pd.DataFrame(resumen).to_csv(
        SALIDA / "exactitud_global_paso10.csv", index=False, encoding="utf-8-sig"
    )

    print("\n=== WEBGUARD IA | PASO 10: McNEMAR ===")
    print(f"Eventos evaluados: {len(datos)}")
    print(tabla.to_string(index=False))
    print(f"\nArchivos guardados en: {SALIDA}")
    print("\nLIMITACION: el analisis agrupa eventos de 30 escenarios sinteticos.")
    print("Los eventos dentro de cada escenario pueden estar correlacionados.")
    print("Por ello, los p-valores por evento son exploratorios y no prueban")
    print("por si solos el rendimiento en trafico real. Reportar esta limitacion.")

if __name__ == "__main__":
    main()
