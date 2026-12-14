import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ARCHIVO = BASE / 'datos' / 'registros_web.csv'


def generar_registros():
    random.seed(2027)
    inicio = datetime(2026, 10, 16, 10, 0, 0)
    registros = []
    identificador = 1

    def agregar(ip, instante, estado, etiqueta, ruta='/login'):
        nonlocal identificador
        registros.append({
            'id': identificador,
            'fecha_hora': instante.strftime('%Y-%m-%d %H:%M:%S'),
            'ip': ip,
            'ruta': ruta,
            'estado': estado,
            'etiqueta_real': etiqueta,
        })
        identificador += 1

    # Usuarios normales: intentos aislados, éxitos y errores ocasionales.
    for i in range(80):
        ip = f'192.0.2.{1 + i % 40}'
        instante = inicio + timedelta(minutes=i * 3)
        agregar(ip, instante, 'fallido' if i % 9 == 0 else 'exitoso', 'normal')

    # Escenario sospechoso: varios fallos desde una IP en un minuto.
    for grupo, ip in enumerate(['198.51.100.10', '198.51.100.20', '198.51.100.30']):
        base = inicio + timedelta(hours=5, minutes=grupo * 10)
        for j in range(8):
            agregar(ip, base + timedelta(seconds=j * 6), 'fallido', 'sospechoso')

    # Ataque lento simulado: no alcanza el umbral de 5 fallos/minuto.
    for j in range(6):
        agregar('203.0.113.90', inicio + timedelta(hours=6, minutes=j * 2), 'fallido', 'sospechoso')

    registros.sort(key=lambda x: x['fecha_hora'])
    ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVO.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=['id', 'fecha_hora', 'ip', 'ruta', 'estado', 'etiqueta_real'])
        escritor.writeheader()
        escritor.writerows(registros)
    return ARCHIVO, len(registros)
