# Detección de cargas de combustible atípicas

[![CI](https://github.com/jramos-silva/deteccion-cargas-atipicas/actions/workflows/ci.yml/badge.svg)](https://github.com/jramos-silva/deteccion-cargas-atipicas/actions/workflows/ci.yml)

Comparación de tres formas de marcar cargas de combustible sospechosas en una flota de camiones: reglas fijas, un puntaje estadístico por camión y un modelo de machine learning (Isolation Forest de scikit-learn). Proyecto de práctica de ciencia de datos.

**Todos los datos son sintéticos.** Se generan con `cargas_atipicas/datos.py` a partir de supuestos de modelado (capacidades de estanque, rendimientos, ruido del sensor). No hay ninguna fuente real detrás.

## El problema

Una carga de combustible se puede revisar contra la telemetría del camión: cuánto subió el nivel del estanque, dónde estaba el camión y cuánto tiempo pasó desde la carga anterior. Revisar todas a mano no escala. La pregunta es qué método deja la lista más corta y más acertada para revisar.

## Datos sintéticos

60 camiones durante un año (~19.500 cargas), con un 2 % de cargas anómalas inyectadas de tres tipos:

| Tipo | Qué simula |
|---|---|
| `facturado_de_mas` | Se factura entre 10 % y 40 % más de lo que entró al estanque |
| `lejos_de_estacion` | La carga queda registrada a más de 3 km de una estación |
| `carga_duplicada` | Segunda carga a los 5-25 minutos de la primera (solo la copia es la anomalía) |

Para que no sea trivial, los datos normales traen ruido que imita fallas reales: el sensor mide entre 8 % y 25 % más que lo facturado, un 3 % de las lecturas del sensor es absurda, un 2 % de las posiciones GPS está corrida y un 8 % de las cargas no tiene lectura de telemetría. Una carga sin lectura **no se puede verificar, pero no es fraude**.

## Método

- **Corte temporal**: entrena con enero-agosto y mide en septiembre-diciembre, para no mirar el futuro.
- **Características** (nunca usan la etiqueta): razón medido/facturado, falta de lectura, litros cargados sobre el espacio libre del estanque, distancia a la estación, minutos desde la carga anterior y z-score robusto (mediana y MAD) de los litros de cada camión, calculado solo con el entrenamiento.
- **Detectores**: reglas fijas (línea base), z-score robusto e Isolation Forest, que se entrena sin etiquetas.
- **Métricas**: precisión, recall y precisión promedio (AP). Los modelos se miden con dos presupuestos de revisión: el 2 % de las cargas y el mismo número de alertas que dispararon las reglas, para comparar parejo.

## Resultados

Semilla 42, `python ejecutar.py` (detalle en `resultados/metricas.md`). Periodo de prueba: 6.563 cargas, 130 anómalas (2,0 %).

| Detector | Alertas | Precisión | Recall | AP |
|---|---|---|---|---|
| Reglas fijas (línea base) | 367 | 0,35 | 1,00 | - |
| Z-score robusto (2 % de cargas) | 131 | 0,38 | 0,38 | 0,38 |
| Z-score robusto (mismas alertas que las reglas) | 367 | 0,15 | 0,43 | 0,38 |
| Isolation Forest (2 % de cargas) | 131 | 0,75 | 0,75 | 0,80 |
| Isolation Forest (mismas alertas que las reglas) | 367 | 0,30 | 0,85 | 0,80 |

![Curva precisión-recall](resultados/precision_recall.png)

### Combinar reglas y modelo

Las reglas encuentran todo pero con muchas falsas alarmas; el modelo es más preciso pero deja pasar algunas. `python combinar.py` prueba cómo se combinan, promediando 8 semillas de datos (detalle en `resultados/combinacion.md`). El modelo marca lo que supera el percentil 98 de sus puntajes de entrenamiento.

| Decisión | Alertas | Precisión | Recall |
|---|---|---|---|
| Reglas | 331 | 0,40 | 1,00 |
| Modelo | 148 | 0,69 | 0,77 |
| **Modelo y reglas a la vez** | **128** | **0,80** | **0,77** |
| Modelo o reglas | 350 | 0,38 | 1,00 |

Pedir que coincidan sube la precisión de 0,69 a 0,80 sin perder recall, con 20 alertas menos. Usar "o" no aporta nada: queda igual que las reglas solas. Es el campo `revisar` de la API. Sigue siendo con datos sintéticos, y que las reglas lleguen a 1,00 de recall es esperable porque buscan justo lo que se inyectó.

## Qué se concluye (y qué no)

- **Con pocas alertas, el modelo ordena mucho mejor.** Si solo se pueden revisar 131 cargas, Isolation Forest acierta el 75 % y encuentra el 75 % de las anomalías; el z-score, el 38 %. Sirve para priorizar cuando la revisión es el cuello de botella.
- **Con las mismas alertas que las reglas, las reglas ganan.** Encuentran el 100 % de las anomalías (el modelo, el 85 %), pero con 235 falsas alarmas: 149 por posiciones GPS corridas y 87 por fallas del sensor. Que lleguen al 100 % era esperable: las anomalías inyectadas son justo las que las reglas buscan. En datos reales, donde aparecen fraudes que nadie previó, el resultado puede cambiar. Aquí no se puede afirmar.
- **El z-score por camión no sirve solo**: no ve las cargas lejos de la estación (recall 0,00 en ese tipo) porque mira únicamente los litros.
- **Lo más difícil para el modelo es la carga facturada de más** (recall 0,70), porque se parece al ruido normal del sensor.
- Con datos sintéticos, la ventaja de un método sobre otro dice más del generador que del problema real. Lo que sí queda demostrado es el procedimiento: corte temporal, comparación al mismo presupuesto de revisión y métricas por tipo de anomalía.

## Límites y siguientes pasos

- Validar con datos reales etiquetados (cargas ya revisadas y confirmadas), donde una verificación fallida no equivale a fraude.
- Probar un modelo supervisado cuando existan etiquetas confirmadas, y combinarlo con las reglas.
- Ajustar umbrales con costos: cuánto cuesta revisar una carga contra cuánto se pierde por una no detectada.

## Cómo correrlo

Probado con Python 3.12.

```bash
pip install -r requirements.txt
python ejecutar.py                       # genera datos, compara y escribe resultados/
python combinar.py                       # reglas y modelo juntos, promedio de 8 semillas
pip install -r requirements-dev.txt     # para las pruebas
python -m pytest                         # pruebas
```

## API

El Isolation Forest también corre como servicio. Al arrancar entrena con los datos sintéticos de enero a agosto y deja el umbral en el percentil 98 del entrenamiento (revisar el 2 % de las cargas).

```bash
docker build -t cargas-atipicas .
docker run -p 8000:8000 cargas-atipicas
# o, sin Docker: uvicorn cargas_atipicas.api:app
```

```bash
curl -X POST localhost:8000/evaluar -H "Content-Type: application/json" -d '{
  "tracto": 7, "fecha": "2025-10-05T14:00:00", "capacidad_l": 500,
  "nivel_antes_pct": 30, "litros_facturados": 600, "litros_medidos": 375,
  "distancia_estacion_km": 25}'
# {"atipica":true,"puntaje":0.80,"umbral":0.58,"alerta_reglas":true,"revisar":true}
```

`atipica` es el modelo, `alerta_reglas` son las reglas fijas y `revisar` es que ambos coincidan (la decisión con mejor precisión, ver arriba). `litros_medidos` puede omitirse si no hubo lectura de telemetría, y `minutos_desde_carga_previa` (por defecto 2.880, dos días) sirve para detectar duplicadas. La documentación interactiva queda en `localhost:8000/docs`. Un tracto que no estaba en el entrenamiento se acepta, pero sin referencia propia: su z-score de litros queda en 0.

## Estructura

```
cargas_atipicas/datos.py        generador de datos sintéticos
cargas_atipicas/deteccion.py    características, reglas, z-score e Isolation Forest
cargas_atipicas/evaluacion.py   corte temporal y métricas
cargas_atipicas/api.py          API (FastAPI) que puntúa una carga
ejecutar.py                     corre todo y guarda tabla y gráfico
combinar.py                     reglas y modelo juntos, promedio de varias semillas
Dockerfile                      imagen de la API
tests/                          pruebas
```

## Licencia

MIT, ver [LICENSE](LICENSE).
