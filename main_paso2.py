import csv
from pathlib import Path
from src.generar_datos import generar_registros
from src.detector_reglas import analizar_registros
from src.detector_ia import entrenar_modelo, evaluar_ia, metricas

BASE = Path(__file__).resolve().parent

def main():
    print('=== WEBGUARD IA | COMPARACION DE REGLAS VS IA ===')
    ruta_csv, n = generar_registros()
    modelo, n_train = entrenar_modelo(BASE / 'resultados' / 'modelo_random_forest.joblib')
    reglas = analizar_registros(ruta_csv)
    ia = evaluar_ia(ruta_csv, modelo)
    por_id = {str(r['id']): r for r in reglas}
    for r in ia:
        r['alerta_reglas'] = por_id[str(r['id'])]['alerta_reglas']
    print(f'Entrenamiento sintetico separado: {n_train} eventos')
    print(f'Prueba (no usada para entrenar): {n} eventos')
    for nombre, campo in [('REGLAS', 'alerta_reglas'), ('RANDOM FOREST', 'alerta_ia')]:
        m = metricas(ia, campo)
        print(f"\n{nombre}: VP={m['VP']} FP={m['FP']} FN={m['FN']} VN={m['VN']}")
        print(f"Precision={m['precision']:.2%} | Sensibilidad={m['sensibilidad']:.2%}")
    destino = BASE / 'resultados' / 'comparacion_ia_reglas.csv'
    with destino.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=list(ia[0].keys()))
        escritor.writeheader()
        escritor.writerows(ia)
    print(f'\nComparacion guardada: {destino}')
    print('IMPORTANTE: evaluacion didactica con datos sinteticos; no representa eficacia real.')

if __name__ == '__main__':
    main()
