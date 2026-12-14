import csv
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path


def analizar_registros(ruta_csv):
    with Path(ruta_csv).open(newline='', encoding='utf-8') as archivo:
        registros = list(csv.DictReader(archivo))
    registros.sort(key=lambda r: r['fecha_hora'])
    ventanas = defaultdict(deque)
    resultados = []
    for r in registros:
        instante = datetime.strptime(r['fecha_hora'], '%Y-%m-%d %H:%M:%S')
        ventana = ventanas[r['ip']]
        while ventana and instante - ventana[0] > timedelta(seconds=60):
            ventana.popleft()
        if r['estado'] == 'fallido':
            ventana.append(instante)
        alerta = int(r['estado'] == 'fallido' and len(ventana) >= 5)
        resultados.append({**r, 'alerta_reglas': alerta})
    return resultados


def calcular_metricas(resultados):
    vp = sum(r['etiqueta_real'] == 'sospechoso' and r['alerta_reglas'] == 1 for r in resultados)
    fp = sum(r['etiqueta_real'] == 'normal' and r['alerta_reglas'] == 1 for r in resultados)
    fn = sum(r['etiqueta_real'] == 'sospechoso' and r['alerta_reglas'] == 0 for r in resultados)
    vn = sum(r['etiqueta_real'] == 'normal' and r['alerta_reglas'] == 0 for r in resultados)
    return {'VP': vp, 'FP': fp, 'FN': fn, 'VN': vn,
            'precision': vp / (vp + fp) if vp + fp else 0,
            'sensibilidad': vp / (vp + fn) if vp + fn else 0}
