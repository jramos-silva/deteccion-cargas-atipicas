"""API que puntua una carga de combustible con el Isolation Forest del proyecto.

Al arrancar entrena con los datos sinteticos anteriores a FECHA_CORTE, igual que ejecutar.py.
"""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from .datos import generar
from .deteccion import ajustar_iforest, caracteristicas, puntaje_iforest, reglas

FECHA_CORTE = pd.Timestamp("2025-09-01")
# Percentil 98 del entrenamiento: equivale a revisar el 2 % de las cargas, como en ejecutar.py.
PERCENTIL_UMBRAL = 98


class Carga(BaseModel):
    tracto: int = Field(ge=1)
    fecha: datetime
    capacidad_l: float = Field(gt=0)
    nivel_antes_pct: float = Field(ge=0, le=100)
    litros_facturados: float = Field(gt=0)
    litros_medidos: float | None = Field(default=None, ge=0, description="Telemetria; vacio si no hubo lectura.")
    distancia_estacion_km: float = Field(ge=0)
    minutos_desde_carga_previa: float = Field(
        default=2880, ge=0, description="Minutos desde la carga anterior del mismo tracto.")


class Resultado(BaseModel):
    atipica: bool
    puntaje: float
    umbral: float
    alerta_reglas: bool
    revisar: bool = Field(description="Modelo y reglas coinciden: la decision con mejor precision (ver combinar.py).")


def entrenar():
    df = generar()
    train = df[df["fecha"] < FECHA_CORTE].reset_index(drop=True)
    X, referencia = caracteristicas(train)
    modelo = ajustar_iforest(X)
    umbral = float(np.percentile(puntaje_iforest(modelo, X), PERCENTIL_UMBRAL))
    return modelo, referencia, umbral


@asynccontextmanager
async def ciclo_de_vida(app):
    app.state.modelo, app.state.referencia, app.state.umbral = entrenar()
    yield


app = FastAPI(title="Cargas de combustible atipicas", lifespan=ciclo_de_vida)


def _tabla(carga):
    """Dos filas (la carga previa y la actual) para que `caracteristicas` calcule el tiempo entre cargas."""
    fila = carga.model_dump(exclude={"minutos_desde_carga_previa"})
    if fila["litros_medidos"] is None:
        fila["litros_medidos"] = float("nan")
    previa = {**fila, "fecha": carga.fecha - timedelta(minutes=carga.minutos_desde_carga_previa)}
    return pd.DataFrame([previa, fila])


@app.get("/salud")
def salud():
    return {"estado": "ok"}


@app.post("/evaluar", response_model=Resultado)
def evaluar(carga: Carga, request: Request):
    estado = request.app.state
    X, _ = caracteristicas(_tabla(carga), referencia=estado.referencia)
    X = X.iloc[[-1]]
    puntaje = float(puntaje_iforest(estado.modelo, X).iloc[0])
    atipica = puntaje >= estado.umbral
    alerta_reglas = bool(reglas(X).iloc[0])
    return Resultado(atipica=atipica, puntaje=puntaje, umbral=estado.umbral,
                     alerta_reglas=alerta_reglas, revisar=atipica and alerta_reglas)
