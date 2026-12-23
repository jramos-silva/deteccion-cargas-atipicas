"""Generador de cargas de combustible sinteticas, con anomalias inyectadas y etiquetadas.

Todo el dato es inventado: no hay ninguna fuente real detras. Los parametros
(capacidades, rendimientos, ruido del sensor) son supuestos de modelado.
"""
import numpy as np
import pandas as pd

TIPOS_ANOMALIA = ("facturado_de_mas", "lejos_de_estacion", "carga_duplicada")


def generar(n_tractos=60, dias=365, semilla=42, tasa_anomalia=0.02, inicio="2025-01-01"):
    """Devuelve un DataFrame con una fila por carga, ordenado por fecha.

    Columnas observables (lo que veria un sistema real): tractos, fecha, capacidad_l,
    nivel_antes_pct, litros_facturados, litros_medidos (telemetria, puede faltar),
    distancia_estacion_km. Columnas de verdad (solo para evaluar): es_anomalia, tipo_anomalia.
    """
    rng = np.random.default_rng(semilla)
    capacidades = rng.choice([400, 500, 600, 700], n_tractos)
    rendimientos = rng.normal(2.8, 0.2, n_tractos).clip(2.2, 3.4)  # km por litro
    t0 = pd.Timestamp(inicio)
    t_fin = t0 + pd.Timedelta(days=dias)
    filas = []

    for t in range(n_tractos):
        cap = float(capacidades[t])
        ts = t0 + pd.Timedelta(hours=float(rng.uniform(0, 72)))
        nivel_post_prev = rng.uniform(0.9, 1.0)
        while ts < t_fin:
            nivel_antes = rng.uniform(0.12, 0.45)
            nivel_post = rng.uniform(0.95, 1.0)
            litros_reales = (nivel_post - nivel_antes) * cap
            km = max(nivel_post_prev - nivel_antes, 0.0) * cap * rendimientos[t]
            horas = km / 50.0 + rng.uniform(2, 10)
            ts = ts + pd.Timedelta(hours=float(horas))
            if ts >= t_fin:
                break

            # Telemetria normal: mide entre 8 % y 25 % mas que lo facturado, con ruido.
            razon_sensor = rng.normal(1.12, 0.06)
            if rng.random() < 0.03:  # falla de sensor: razon sin sentido, no es fraude
                razon_sensor = rng.uniform(0.6, 1.4)
            litros_facturados = litros_reales
            distancia = abs(rng.normal(0.1, 0.12))
            if rng.random() < 0.02:  # error de GPS: lejos sin ser fraude
                distancia = rng.uniform(1, 5)

            es_anomalia, tipo = False, ""
            if rng.random() < tasa_anomalia:
                es_anomalia = True
                tipo = str(rng.choice(TIPOS_ANOMALIA, p=[0.6, 0.2, 0.2]))
                if tipo == "facturado_de_mas":
                    litros_facturados = litros_reales * rng.uniform(1.10, 1.40)
                elif tipo == "lejos_de_estacion":
                    distancia = rng.uniform(3, 40)

            litros_medidos = litros_reales * razon_sensor
            if rng.random() < 0.08:  # sin lectura de telemetria (tracto apagado, sin senal)
                litros_medidos = np.nan

            # En una duplicada la anomalia es la segunda fila; la original es una carga normal.
            es_original_de_duplicada = es_anomalia and tipo == "carga_duplicada"
            filas.append((t + 1, ts, cap, nivel_antes * 100, litros_facturados,
                          litros_medidos, distancia,
                          es_anomalia and not es_original_de_duplicada,
                          "" if es_original_de_duplicada else tipo))

            if es_original_de_duplicada:
                ts_dup = ts + pd.Timedelta(minutes=float(rng.uniform(5, 25)))
                filas.append((t + 1, ts_dup, cap, nivel_antes * 100,
                              litros_facturados * rng.uniform(0.3, 0.9),
                              np.nan, distancia, True, tipo))
            nivel_post_prev = nivel_post

    df = pd.DataFrame(filas, columns=[
        "tracto", "fecha", "capacidad_l", "nivel_antes_pct", "litros_facturados",
        "litros_medidos", "distancia_estacion_km", "es_anomalia", "tipo_anomalia"])
    return df.sort_values("fecha").reset_index(drop=True)
