"""Metricas y comparacion de los detectores con un corte temporal."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from .deteccion import (ajustar_iforest, caracteristicas, puntaje_iforest,
                        puntaje_z, reglas)


def precision_recall_en_top(y, puntaje, k):
    """Precision y recall si se revisan solo las `k` cargas con mayor puntaje."""
    k = max(int(k), 1)
    orden = np.argsort(-np.asarray(puntaje), kind="stable")[:k]
    aciertos = int(np.asarray(y)[orden].sum())
    total = int(np.sum(y))
    return aciertos / k, (aciertos / total if total else float("nan"))


def comparar(df, fecha_corte, presupuesto=0.02, semilla=0):
    """Entrena con lo anterior a `fecha_corte` y mide en lo posterior.

    Cada modelo se mide con dos presupuestos de revision: el 2 % de las cargas y el mismo
    numero de alertas que dispararon las reglas (comparacion justa). Devuelve (tabla, curvas, por_tipo).
    """
    train = df[df["fecha"] < fecha_corte].reset_index(drop=True)
    test = df[df["fecha"] >= fecha_corte].reset_index(drop=True)
    X_train, ref = caracteristicas(train)
    X_test, _ = caracteristicas(test, referencia=ref)
    y = test["es_anomalia"].astype(int)

    modelo = ajustar_iforest(X_train, semilla)
    puntajes = {
        "Z-score robusto por tracto": puntaje_z(X_test),
        "Isolation Forest": puntaje_iforest(modelo, X_test),
    }
    flags = reglas(X_test)

    filas, curvas = [], {}
    p = flags.sum()
    filas.append({"detector": "Reglas fijas (linea base)",
                  "alertas": int(p),
                  "precision": float(y[flags == 1].mean()) if p else float("nan"),
                  "recall": float(flags[y == 1].mean()) if y.sum() else float("nan"),
                  "AP": float("nan")})
    k_reglas = max(int(p), 1)
    k_fijo = max(int(round(len(y) * presupuesto)), 1)
    por_tipo = {"Reglas fijas (linea base)": _recall_por_tipo(test, flags == 1)}
    for nombre, s in puntajes.items():
        ap = float(average_precision_score(y, s)) if y.sum() else float("nan")
        for k, etiqueta in ((k_fijo, f"{nombre} (2 % de cargas)"),
                            (k_reglas, f"{nombre} (mismas alertas que las reglas)")):
            pr, rc = precision_recall_en_top(y, s, k)
            filas.append({"detector": etiqueta, "alertas": k, "precision": pr, "recall": rc, "AP": ap})
        por_tipo[nombre] = _recall_por_tipo(test, _top_k(s, k_reglas))
        curvas[nombre] = precision_recall_curve(y, s)[:2]
    tabla = pd.DataFrame(filas)
    tabla.attrs.update(n_test=len(y), anomalias_test=int(y.sum()), n_train=len(train))
    return tabla, curvas, pd.DataFrame(por_tipo)


def _top_k(puntaje, k):
    marca = np.zeros(len(puntaje), dtype=bool)
    marca[np.argsort(-np.asarray(puntaje), kind="stable")[:max(int(k), 1)]] = True
    return marca


def _recall_por_tipo(test, marcadas):
    """Recall de cada tipo de anomalia, con las mismas alertas para todos."""
    anomalas = test[test["es_anomalia"]]
    return anomalas.groupby("tipo_anomalia").apply(
        lambda g: float(np.mean(np.asarray(marcadas)[g.index])), include_groups=False)
