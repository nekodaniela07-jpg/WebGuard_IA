from collections import defaultdict, deque
from datetime import datetime, timedelta
import csv
from pathlib import Path
import random
import joblib
from sklearn.ensemble import RandomForestClassifier

CAMPOS = ['fallos_60s', 'fallos_15min', 'racha_fallos', 'segundos_desde_anterior']

def extraer_variables(registros):
    ventanas_60 = defaultdict(deque)
    ventanas_15 = defaultdict(deque)
    ultimo = {}
    rachas = defaultdict(int)
    salida = []
    for r in sorted(registros, key=lambda x: x['fecha_hora']):
        t = datetime.strptime(r['fecha_hora'], '%Y-%m-%d %H:%M:%S')
        ip = r['ip']
        v60, v15 = ventanas_60[ip], ventanas_15[ip]
        while v60 and t-v60[0] > timedelta(seconds=60): v60.popleft()
        while v15 and t-v15[0] > timedelta(minutes=15): v15.popleft()
        if r['estado'] == 'fallido':
            v60.append(t)
            v15.append(t)
            rachas[ip] += 1
        else:
            rachas[ip] = 0
        espera = min((t-ultimo[ip]).total_seconds(), 3600) if ip in ultimo else 3600
        ultimo[ip] = t
        salida.append({**r, 'fallos_60s': len(v60), 'fallos_15min': len(v15),
                       'racha_fallos': rachas[ip], 'segundos_desde_anterior': max(0, espera)})
    return salida

def generar_entrenamiento():
    """Escenarios sintéticos independientes del CSV usado para evaluación."""
    from datetime import datetime
    rng = random.Random(1027)
    base = datetime(2026, 9, 1, 8, 0)
    filas = []
    n = 0
    for grupo in range(240):
        tipo = grupo % 4
        ip = f'10.{grupo // 200}.{(grupo // 50) % 4}.{grupo % 50 + 1}'
        inicio = base + timedelta(hours=grupo)
        cantidad = rng.randint(4, 12) if tipo != 0 else rng.randint(3, 8)
        for j in range(cantidad):
            n += 1
            if tipo == 0: # normal: fallos ocasionales, espaciados
                delta = j * rng.randint(100, 180)
                estado = 'fallido' if j % 4 == 0 else 'exitoso'
                etiqueta = 'normal'
            elif tipo == 1: # ataque rapido
                delta = j * rng.randint(3, 9)
                estado, etiqueta = 'fallido', 'sospechoso'
            elif tipo == 2: # ataque lento
                delta = j * rng.randint(95, 135)
                estado, etiqueta = 'fallido', 'sospechoso'
            else: # usuario normal con varios errores y recuperacion
                delta = j * rng.randint(35, 70)
                estado = 'fallido' if j < 3 else 'exitoso'
                etiqueta = 'normal'
            filas.append({'id': n, 'fecha_hora': (inicio + timedelta(seconds=delta)).strftime('%Y-%m-%d %H:%M:%S'),
                          'ip': ip, 'ruta': '/login', 'estado': estado, 'etiqueta_real': etiqueta})
    return filas

def entrenar_modelo(ruta_modelo):
    filas = extraer_variables(generar_entrenamiento())
    X = [[r[c] for c in CAMPOS] for r in filas]
    y = [int(r['etiqueta_real'] == 'sospechoso') for r in filas]
    modelo = RandomForestClassifier(n_estimators=120, max_depth=7, random_state=27, class_weight='balanced')
    modelo.fit(X, y)
    Path(ruta_modelo).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta_modelo)
    return modelo, len(filas)

def evaluar_ia(ruta_csv, modelo):
    with Path(ruta_csv).open(newline='', encoding='utf-8') as f:
        registros = list(csv.DictReader(f))
    filas = extraer_variables(registros)
    pred = modelo.predict([[r[c] for c in CAMPOS] for r in filas])
    for r, p in zip(filas, pred):
        r['alerta_ia'] = int(p)
    return filas

def metricas(filas, campo):
    vp = sum(r['etiqueta_real']=='sospechoso' and int(r[campo])==1 for r in filas)
    fp = sum(r['etiqueta_real']=='normal' and int(r[campo])==1 for r in filas)
    fn = sum(r['etiqueta_real']=='sospechoso' and int(r[campo])==0 for r in filas)
    vn = sum(r['etiqueta_real']=='normal' and int(r[campo])==0 for r in filas)
    return dict(VP=vp, FP=fp, FN=fn, VN=vn, precision=vp/(vp+fp) if vp+fp else 0,
                sensibilidad=vp/(vp+fn) if vp+fn else 0)
