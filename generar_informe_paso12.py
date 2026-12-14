
from pathlib import Path
import pandas as pd

# Rutas del proyecto
base = Path(__file__).resolve().parent
carpeta = base / "resultados" / "experimento_paso12"

archivo_predicciones = carpeta / "predicciones_openssh.csv"
archivo_resumen = carpeta / "resumen_por_ip.csv"
archivo_variables = carpeta / "ssh_variables_modelo_corregido.csv"

archivo_salida = carpeta / "informe_evaluacion_externa_paso12.md"

# Comprobar archivos
for archivo in [archivo_predicciones, archivo_resumen, archivo_variables]:
    if not archivo.exists():
        raise FileNotFoundError(f"No se encontro: {archivo.name}")

# Leer resultados
pred = pd.read_csv(archivo_predicciones)
resumen = pd.read_csv(archivo_resumen)
variables = pd.read_csv(archivo_variables)

# Comprobar columnas necesarias
campos = [
    "fallos_60s",
    "fallos_15min",
    "racha_fallos",
    "segundos_desde_anterior"
]

for campo in campos:
    if campo not in pred.columns:
        raise ValueError(f"Falta la columna: {campo}")

# Calcular resultados generales
total = len(pred)
alertas = int(pred["alerta_ia"].sum())
sin_alerta = total - alertas
tasa_alertas = alertas / total * 100 if total else 0
promedio_score = pred["probabilidad_sospechosa"].mean() * 100

ips = pred["ip"].nunique()
faltantes = int(variables[campos].isnull().sum().sum())

# Obtener las cinco IP con mas eventos
top_ips = resumen.sort_values(
    by="eventos", ascending=False
).head(5)

# Construir tabla de direcciones IP
tabla_ips = [
    "| Direccion IP | Eventos | Alertas | Porcentaje de alertas |",
    "|---|---:|---:|---:|"
]

for _, fila in top_ips.iterrows():
    tabla_ips.append(
        f"| {fila['ip']} | {int(fila['eventos'])} | "
        f"{int(fila['alertas'])} | "
        f"{fila['porcentaje_alertas']:.2f}% |"
    )

# Crear informe
informe = f"""# Informe de evaluacion externa - Paso 12

## 1. Objetivo

Realizar una evaluacion exploratoria del modelo de inteligencia
artificial de WebGuard IA utilizando registros del conjunto
OpenSSH_2k de Loghub.

El objetivo fue observar el comportamiento del modelo ante
intentos explicitos de autenticacion SSH fallida, sin modificar
ni reentrenar el modelo original.

## 2. Fuente de datos

Se utilizo el archivo OpenSSH_2k.log del repositorio Loghub.

El conjunto de datos pertenece al repositorio publico Loghub,
que reúne registros de sistemas para investigaciones de análisis
de bitacoras. La muestra OpenSSH_2k contiene 2,000 líneas de
registros.

Puedes consultar la fuente original:
[OpenSSH_2k.log en GitHub](https://github.com/logpai/loghub-2.0/blob/main/2k_dataset/OpenSSH/OpenSSH_2k.log).

El archivo contiene registros de actividad SSH. Para esta
evaluacion se seleccionaron exclusivamente los eventos que
contenian el mensaje explicito "Failed password".

Se procesaron {total} eventos y se identificaron {ips}
direcciones IP diferentes.

Los eventos exitosos y los mensajes de intentos repetidos
agrupados no se incorporaron a esta reconstruccion.

## 3. Preparacion de los datos

Se extrajeron las direcciones IP y las fechas de los eventos.
Posteriormente, se reconstruyeron las cuatro variables que
utiliza el modelo:

- Fallos en los ultimos 60 segundos.
- Fallos en los ultimos 15 minutos.
- Racha de fallos.
- Segundos desde el evento anterior.

Debido a que únicamente se procesaron eventos explícitos de
autenticacion fallida, la variable de racha de fallos representa
la continuidad de esos eventos seleccionados. No contempla
posibles eventos exitosos intermedios que pudieran interrumpir
una racha en la actividad SSH completa.

Las variables se calcularon utilizando la funcion
extraer_variables() del proyecto.

Se utilizo el año 2000 como referencia tecnica para ordenar
los registros y calcular intervalos, debido a que el archivo
original no especifica el año real.

Registros procesados: {len(variables)}
Valores faltantes en las cuatro variables: {faltantes}

## 4. Modelo utilizado

Se utilizo el modelo Random Forest original de WebGuard IA,
almacenado en:

resultados/modelo_random_forest.joblib

No se realizo un nuevo entrenamiento ni se modificaron sus
parametros.

Se utilizo un umbral de decision de 0.50. Los registros con
una puntuacion igual o superior a dicho umbral generaron
una alerta.

## 5. Resultados generales

| Indicador | Resultado |
|---|---:|
| Eventos evaluados | {total} |
| Alertas generadas | {alertas} |
| Eventos sin alerta | {sin_alerta} |
| Tasa de alertas | {tasa_alertas:.2f}% |
| Puntuacion promedio de sospecha | {promedio_score:.2f}% |
| Direcciones IP identificadas | {ips} |

La tasa de alertas del {tasa_alertas:.2f}% representa la proporción
de eventos que superaron el umbral de decisión de 0.50 y fueron
clasificados como sospechosos por el modelo. Por otra parte, la
puntuación promedio de sospecha del {promedio_score:.2f}% corresponde
al promedio de los valores obtenidos mediante `predict_proba` para la
clase sospechosa. Ninguno de estos indicadores representa la precisión
real del modelo ni confirma que los eventos correspondan a ataques.

## 6. Analisis por direccion IP

Las cinco direcciones con mayor cantidad de eventos fueron:

{chr(10).join(tabla_ips)}

Los resultados permiten observar la concentracion de eventos
y alertas en determinadas direcciones IP.

Estas alertas representan predicciones del modelo y no
confirmaciones independientes de ataques reales.

## 7. Limitaciones

La evaluacion presenta las siguientes limitaciones:

1. Se analizaron unicamente intentos explicitos de
   autenticacion fallida.
2. No se dispone de etiquetas completas y verificadas para
   todos los eventos.
3. Los eventos exitosos fueron excluidos, por lo que las
   rachas de fallos no representan necesariamente la secuencia
   completa de actividad SSH.
4. Los mensajes de intentos repetidos agrupados no se
   expandieron, porque no se conocen los tiempos individuales.
5. El año 2000 se utilizo solamente como referencia tecnica
   para calcular intervalos; no representa el año real.
6. No es posible calcular exactitud, precision, sensibilidad
   o especificidad confiables con este conjunto sin etiquetas
   completas.

Por estas razones, los resultados deben considerarse una
evaluacion exploratoria externa y no una validacion definitiva
del rendimiento del modelo.

## 8. Conclusion

El modelo Random Forest original de WebGuard IA proceso
{total} intentos explicitos de autenticacion fallida y genero
{alertas} alertas, equivalentes al {tasa_alertas:.2f}% de los
eventos analizados.

El analisis por direccion IP permitio observar concentraciones
de actividad y patrones que el modelo considero sospechosos.

Esta evaluacion aporta evidencia exploratoria sobre el
funcionamiento del prototipo con registros externos. Sin
embargo, es necesario realizar futuras pruebas con registros
SSH que incluyan etiquetas verificadas y eventos exitosos
y fallidos para medir de manera completa su rendimiento.

---

**Proyecto:** WebGuard IA  
**Evaluacion:** Paso 12 - Validacion externa exploratoria  
**Modelo:** Random Forest original  
**Umbral:** 0.50  
**Fuente:** OpenSSH_2k - Loghub

## Referencia

Zhu, J., He, S., He, P., Liu, J., y Lyu, M. (2023). *Loghub:
A Large Collection of System Log Datasets for AI-driven Log Analytics*.
IEEE International Symposium on Software Reliability Engineering
(ISSRE). https://doi.org/10.1109/ISSRE59848.2023.00071
"""

# Guardar informe
archivo_salida.write_text(informe, encoding="utf-8")

print("INFORME GENERADO CORRECTAMENTE")
print("Eventos evaluados:", total)
print("Alertas:", alertas)
print("Sin alerta:", sin_alerta)
print("Tasa de alertas:", f"{tasa_alertas:.2f}%")
print("Direcciones IP:", ips)
print("Valores faltantes:", faltantes)
print("\nArchivo generado:", archivo_salida)
