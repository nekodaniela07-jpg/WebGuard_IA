import csv
from pathlib import Path
from src.generar_datos import generar_registros
from src.detector_reglas import analizar_registros, calcular_metricas

BASE = Path(__file__).resolve().parent


def main():
    print('=== WEBGUARD IA | PRIMER PROTOTIPO ===')
    archivo, cantidad = generar_registros()
    print(f'Registros simulados: {cantidad}')
    resultados = analizar_registros(archivo)
    metricas = calcular_metricas(resultados)
    destino = BASE / 'resultados' / 'alertas_reglas.csv'
    destino.parent.mkdir(exist_ok=True)
    with destino.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        escritor.writeheader()
        escritor.writerows(resultados)
    print('\nRESULTADOS DEL DETECTOR POR REGLAS')
    print(f"Verdaderos positivos: {metricas['VP']}")
    print(f"Falsos positivos: {metricas['FP']}")
    print(f"Falsos negativos: {metricas['FN']}")
    print(f"Verdaderos negativos: {metricas['VN']}")
    print(f"Precision: {metricas['precision']:.2%}")
    print(f"Sensibilidad: {metricas['sensibilidad']:.2%}")
    print(f'Archivo generado: {destino}')
    print('\nNOTA: Son datos sinteticos de demostracion, no evidencia de rendimiento real.')


if __name__ == '__main__':
    main()
