"""Mide si combinar reglas y modelo mejora la decision, promediando varias semillas.

Cada semilla genera datos nuevos, entrena con enero-agosto y mide en septiembre-diciembre.
El umbral del modelo es el percentil 98 de sus puntajes de entrenamiento (como en la API).
"""
import os

import numpy as np
import pandas as pd

from cargas_atipicas.datos import generar
from cargas_atipicas.deteccion import ajustar_iforest, caracteristicas, puntaje_iforest, reglas

CORTE = pd.Timestamp("2025-09-01")
SEMILLAS = range(1, 9)
SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")


def una_semilla(semilla):
    df = generar(semilla=semilla)
    train = df[df["fecha"] < CORTE].reset_index(drop=True)
    test = df[df["fecha"] >= CORTE].reset_index(drop=True)
    X_train, referencia = caracteristicas(train)
    X_test, _ = caracteristicas(test, referencia=referencia)
    modelo = ajustar_iforest(X_train)
    umbral = np.percentile(puntaje_iforest(modelo, X_train), 98)
    y = test["es_anomalia"].to_numpy()
    r = reglas(X_test).to_numpy().astype(bool)
    m = (puntaje_iforest(modelo, X_test) >= umbral).to_numpy()
    estrategias = {"Reglas": r, "Modelo": m, "Modelo Y reglas": m & r, "Modelo O reglas": m | r}
    return {nombre: (int(f.sum()), float(y[f].mean()) if f.any() else float("nan"),
                     float(f[y].mean())) for nombre, f in estrategias.items()}


def main():
    corridas = [una_semilla(s) for s in SEMILLAS]
    lineas = [f"Promedio de {len(corridas)} semillas (periodo de prueba de cada una).", "",
              "| Decision | Alertas | Precision | Recall |", "|---|---|---|---|"]
    for nombre in corridas[0]:
        alertas, precision, recall = (np.nanmean([c[nombre][i] for c in corridas]) for i in range(3))
        lineas.append(f"| {nombre} | {alertas:.0f} | {precision:.2f} | {recall:.2f} |")
    texto = "\n".join(lineas)
    os.makedirs(SALIDA, exist_ok=True)
    with open(os.path.join(SALIDA, "combinacion.md"), "w", encoding="utf-8") as fh:
        fh.write(texto + "\n")
    print(texto)


if __name__ == "__main__":
    main()
