"""Tres detectores de cargas atipicas: reglas, z-score robusto por tracto e Isolation Forest.

Las caracteristicas nunca usan las columnas de verdad (es_anomalia, tipo_anomalia).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

COLUMNAS_VERDAD = ("es_anomalia", "tipo_anomalia")
CARACTERISTICAS = ["razon_medido_facturado", "sin_lectura", "ocupacion_estanque",
                   "distancia_estacion_km", "log_min_desde_previa", "z_litros"]


def caracteristicas(df, referencia=None):
    """Arma la tabla de caracteristicas. `referencia` (mediana y MAD por tracto) se calcula
    con los datos de entrenamiento y se reutiliza en prueba para no mirar el futuro."""
    X = pd.DataFrame(index=df.index)
    sin_lectura = df["litros_medidos"].isna()
    X["sin_lectura"] = sin_lectura.astype(float)
    X["razon_medido_facturado"] = (df["litros_medidos"] / df["litros_facturados"]).where(~sin_lectura, 1.0)
    libre = df["capacidad_l"] * (1 - df["nivel_antes_pct"] / 100)
    X["ocupacion_estanque"] = df["litros_facturados"] / libre
    X["distancia_estacion_km"] = df["distancia_estacion_km"]
    previa = df.groupby("tracto")["fecha"].diff().dt.total_seconds().div(60)
    X["log_min_desde_previa"] = np.log1p(previa.fillna(previa.max() if previa.notna().any() else 0))

    frac = df["litros_facturados"] / df["capacidad_l"]
    if referencia is None:
        g = frac.groupby(df["tracto"])
        mediana = g.median()
        mad = g.apply(lambda s: (s - s.median()).abs().median())
        referencia = pd.DataFrame({"mediana": mediana, "mad": mad.replace(0, np.nan)})
    ref = referencia.reindex(df["tracto"]).reset_index(drop=True)
    ref.index = df.index
    X["z_litros"] = ((frac - ref["mediana"]) / (1.4826 * ref["mad"])).fillna(0.0)
    return X, referencia


def reglas(X):
    """Linea base: reglas fijas de revision manual. Sin lectura de telemetria no se puede
    verificar la carga: no se marca (queda para revision manual, no es fraude)."""
    r_faltante = (X["razon_medido_facturado"] < 0.90) & (X["sin_lectura"] == 0)
    r_sobre = X["ocupacion_estanque"] > 1.02
    r_lejos = X["distancia_estacion_km"] > 1.0
    r_duplicada = X["log_min_desde_previa"] < np.log1p(30)
    return (r_faltante | r_sobre | r_lejos | r_duplicada).astype(int)


def puntaje_z(X):
    """Puntaje = |z robusto| de los litros cargados respecto de lo normal de ese tracto."""
    return X["z_litros"].abs()


def ajustar_iforest(X_train, semilla=0):
    modelo = IsolationForest(n_estimators=300, contamination="auto", random_state=semilla)
    modelo.fit(X_train[CARACTERISTICAS])
    return modelo


def puntaje_iforest(modelo, X):
    return pd.Series(-modelo.score_samples(X[CARACTERISTICAS]), index=X.index)
