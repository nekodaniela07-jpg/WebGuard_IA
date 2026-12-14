"""WebGuard IA - Paso 9: prueba de cambio de escenarios sinteticos.
No entrena ni modifica el modelo. Requiere los archivos de pasos 2 y 5.
"""
from pathlib import Path
from datetime import datetime, timedelta
import random
import csv
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from src.detector_reglas import analizar_registros
from src.detector_ia import extraer_variables, CAMPOS

RAIZ = Path(__file__).resolve().parent
MODELO = RAIZ / 'resultados' / 'modelo_random_forest.joblib'
SALIDA = RAIZ / 'resultados' / 'experimento_paso9'
COLUMNAS = ['id', 'fecha_hora', 'ip', 'ruta', 'estado', 'etiqueta_real']
SEMILLAS = range(7200, 7230)
UMBRAL = 0.95  # Se fijo en el paso 6, no se ajusta aqui.


def generar_escenario(seed):
    """Generador alternativo: trafico con distintas cadencias y proporciones.
    Etiquetas por origen del escenario, no por salida de los detectores.
    """
    rng = random.Random(seed)
    base = datetime(2026, 12, 1, 8)
    filas = []

    def insertar(ip, segundo, estado, etiqueta):
        filas.append({'id': 0,
                      'fecha_hora': (base + timedelta(seconds=segundo)).strftime('%Y-%m-%d %H:%M:%S'),
                      'ip': ip, 'ruta': '/login', 'estado': estado,
                      'etiqueta_real': etiqueta})

    # Trafico normal: usuarios con ritmos variados, incluyendo errores honestos.
    for usuario in range(26):
        ip = f'192.0.2.{usuario + 50}'
        comienzo = usuario * 900
        t = comienzo
        for _ in range(rng.randint(2, 9)):
            t += rng.randint(20, 300)
            insertar(ip, t, 'fallido' if rng.random() < 0.32 else 'exitoso', 'normal')

    # Normales con muchos errores seguidos (casos propensos a falsos positivos).
    for usuario in range(6):
        ip = f'198.51.100.{usuario + 70}'
        t = 26000 + usuario * 1200
        for _ in range(rng.randint(4, 9)):
            insertar(ip, t, 'fallido', 'normal')
            t += rng.randint(4, 22)
        insertar(ip, t + 90, 'exitoso', 'normal')

    # Actividad sospechosa: ataques mas lentos e intermitentes.
    for grupo in range(7):
        ip = f'203.0.113.{grupo + 100}'
        t = 35000 + grupo * 1500
        for _ in range(rng.randint(6, 15)):
            insertar(ip, t, 'fallido', 'sospechoso')
            t += rng.randint(40, 270) if grupo % 2 else rng.randint(2, 18)

    filas.sort(key=lambda f: (f['fecha_hora'], f['ip']))
    for numero, fila in enumerate(filas, 1):
        fila['id'] = numero
    return filas


def matriz(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    return {'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'precision': tp / (tp + fp) if tp + fp else 0,
            'sensibilidad': tp / (tp + fn) if tp + fn else 0,
            'tasa_fp': fp / (fp + tn) if fp + tn else 0}


def main():
    if not MODELO.exists():
        raise SystemExit('Falta el modelo. Ejecuta primero: py main_paso2.py')
    SALIDA.mkdir(parents=True, exist_ok=True)
    modelo = joblib.load(MODELO)  # Solo cargar modelos creados localmente por ti.
    clases = list(modelo.classes_)
    indice = next((clases.index(c) for c in (1, '1', 'sospechoso') if c in clases), None)
    if indice is None:
        raise SystemExit(f'No se reconoce la clase positiva del modelo: {clases}')
    resultados = []
    for numero, semilla in enumerate(SEMILLAS, 1):
        registros = generar_escenario(semilla)
        ruta = SALIDA / f'escenario_{numero:02d}.csv'
        with ruta.open('w', encoding='utf-8', newline='') as f:
            escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
            escritor.writeheader()
            escritor.writerows(registros)
        reglas = analizar_registros(ruta)
        variables = extraer_variables(registros)
        if len(variables) != len(registros):
            raise ValueError('La cantidad de variables no coincide con los eventos')
        mapa = {str(f['id']): int(f['alerta_reglas']) for f in reglas}
        pred_reglas = [mapa[str(f['id'])] for f in variables]
        x = np.asarray([[f[c] for c in CAMPOS] for f in variables])
        probabilidades = modelo.predict_proba(x)[:, indice]
        y = [int(f['etiqueta_real'] == 'sospechoso') for f in variables]
        for nombre, pred in [('Reglas fijas', pred_reglas),
                             ('IA original', probabilidades >= .50),
                             ('IA ajustada', probabilidades >= UMBRAL)]:
            resultados.append({'prueba': numero, 'semilla': semilla,
                               'metodo': nombre, 'eventos': len(registros),
                               **matriz(y, pred)})
        print(f'Escenario alternativo {numero:02d}/30 completado')

    df = pd.DataFrame(resultados)
    df.to_csv(SALIDA / 'resultados_individuales.csv', index=False, encoding='utf-8-sig')
    # Acumular matrices y calcular metricas globales; no promediar porcentajes.
    totales = df.groupby('metodo', as_index=False)[['TP', 'FP', 'FN', 'TN']].sum()
    filas = []
    for _, f in totales.iterrows():
        tp, fp, fn, tn = (int(f[k]) for k in ('TP', 'FP', 'FN', 'TN'))
        filas.append({'metodo': f['metodo'], **matriz([1] * tp + [0] * fp + [1] * fn + [0] * tn,
                                                      [1] * tp + [1] * fp + [0] * fn + [0] * tn)})
    resumen = pd.DataFrame(filas)
    resumen.to_csv(SALIDA / 'resumen_global.csv', index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(9, 5))
    nombres = resumen['metodo'].tolist()
    pos = np.arange(len(nombres))
    ancho = .35
    ax.bar(pos - ancho / 2, resumen['precision'] * 100, ancho, label='Precision')
    ax.bar(pos + ancho / 2, resumen['sensibilidad'] * 100, ancho, label='Sensibilidad')
    ax.set_xticks(pos, nombres)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Porcentaje (%)')
    ax.set_title('30 escenarios alternativos sinteticos')
    ax.legend()
    fig.tight_layout()
    fig.savefig(SALIDA / 'comparacion_escenarios_alternativos.png', dpi=170)
    plt.close(fig)
    print('\n=== PASO 9: PRUEBA DE CAMBIO DE ESCENARIOS ===')
    for _, fila in resumen.iterrows():
        print(f"{fila['metodo']}: precision={fila['precision']:.2%}, "
              f"sensibilidad={fila['sensibilidad']:.2%}, FP={int(fila['FP'])}, "
              f"FN={int(fila['FN'])}, tasa FP={fila['tasa_fp']:.2%}")
    print(f'Archivos guardados en: {SALIDA}')
    print('LIMITACION: pruebas sinteticas alternativas, NO trafico real.')
    print('Las semillas son distintas, pero no garantizan independencia del entrenamiento.')


if __name__ == '__main__':
    main()
