import unittest

import numpy as np
import pandas as pd

from cargas_atipicas.datos import generar
from cargas_atipicas.deteccion import CARACTERISTICAS, caracteristicas, reglas
from cargas_atipicas.evaluacion import comparar, precision_recall_en_top


class TestDatos(unittest.TestCase):
    def test_misma_semilla_mismos_datos(self):
        a = generar(n_tractos=5, dias=60, semilla=1)
        b = generar(n_tractos=5, dias=60, semilla=1)
        pd.testing.assert_frame_equal(a, b)

    def test_hay_anomalias_y_estan_etiquetadas(self):
        df = generar(n_tractos=20, dias=120, semilla=3, tasa_anomalia=0.05)
        self.assertGreater(df["es_anomalia"].sum(), 0)
        self.assertTrue((df.loc[df["es_anomalia"], "tipo_anomalia"] != "").all())
        self.assertTrue((df.loc[~df["es_anomalia"], "tipo_anomalia"] == "").all())


class TestCaracteristicas(unittest.TestCase):
    def test_no_usa_columnas_de_verdad(self):
        X, _ = caracteristicas(generar(n_tractos=3, dias=30))
        self.assertNotIn("es_anomalia", X.columns)
        self.assertNotIn("tipo_anomalia", X.columns)
        self.assertEqual(sorted(X.columns), sorted(CARACTERISTICAS))

    def test_una_sola_carga_no_rompe(self):
        df = generar(n_tractos=1, dias=30).head(1)
        X, _ = caracteristicas(df)
        self.assertEqual(len(X), 1)
        self.assertFalse(X.isna().any().any())


class TestReglas(unittest.TestCase):
    def _fila(self, **cambios):
        base = {"razon_medido_facturado": 1.12, "sin_lectura": 0.0, "ocupacion_estanque": 0.95,
                "distancia_estacion_km": 0.1, "log_min_desde_previa": np.log1p(600), "z_litros": 0.0}
        base.update(cambios)
        return pd.DataFrame([base])

    def test_carga_normal_no_se_marca(self):
        self.assertEqual(int(reglas(self._fila()).iloc[0]), 0)

    def test_facturado_sobre_lo_medido_se_marca(self):
        self.assertEqual(int(reglas(self._fila(razon_medido_facturado=0.8)).iloc[0]), 1)

    def test_sin_lectura_no_se_marca_por_faltante(self):
        # razon imputada en 1.0 y sin_lectura=1: no se puede verificar, no es fraude
        self.assertEqual(int(reglas(self._fila(razon_medido_facturado=1.0, sin_lectura=1.0)).iloc[0]), 0)

    def test_lejos_de_estacion_se_marca(self):
        self.assertEqual(int(reglas(self._fila(distancia_estacion_km=12)).iloc[0]), 1)

    def test_tabla_vacia(self):
        vacia = self._fila().iloc[0:0]
        self.assertEqual(len(reglas(vacia)), 0)


class TestEvaluacion(unittest.TestCase):
    def test_precision_recall_en_top(self):
        y = np.array([1, 0, 0, 1, 0])
        puntaje = np.array([0.9, 0.1, 0.2, 0.8, 0.3])
        self.assertEqual(precision_recall_en_top(y, puntaje, 2), (1.0, 1.0))

    def test_sin_anomalias_no_revienta(self):
        self.assertTrue(np.isnan(precision_recall_en_top(np.zeros(4), np.arange(4), 2)[1]))

    def test_comparar_devuelve_los_tres_detectores(self):
        df = generar(n_tractos=15, dias=240, semilla=5, tasa_anomalia=0.04)
        tabla, curvas, por_tipo = comparar(df, pd.Timestamp("2025-07-01"))
        self.assertEqual(len(curvas), 2)
        self.assertIn("Reglas fijas (linea base)", tabla["detector"].values)
        self.assertTrue(tabla["precision"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
