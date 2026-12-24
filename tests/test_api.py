import unittest

from fastapi.testclient import TestClient

from cargas_atipicas.api import app

NORMAL = {"tracto": 7, "fecha": "2025-10-05T14:00:00", "capacidad_l": 500,
          "nivel_antes_pct": 30, "litros_facturados": 335, "litros_medidos": 375,
          "distancia_estacion_km": 0.1}


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contexto = TestClient(app)
        cls.cliente = cls.contexto.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.contexto.__exit__(None, None, None)

    def evaluar(self, **cambios):
        return self.cliente.post("/evaluar", json={**NORMAL, **cambios})

    def test_salud(self):
        self.assertEqual(self.cliente.get("/salud").json(), {"estado": "ok"})

    def test_carga_normal_no_es_atipica(self):
        r = self.evaluar()
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["atipica"])
        self.assertFalse(r.json()["alerta_reglas"])
        self.assertFalse(r.json()["revisar"])

    def test_facturada_de_mas_y_lejos_es_atipica(self):
        r = self.evaluar(litros_facturados=600, distancia_estacion_km=25).json()
        self.assertTrue(r["atipica"])
        self.assertTrue(r["alerta_reglas"])
        self.assertTrue(r["revisar"])
        self.assertGreater(r["puntaje"], r["umbral"])

    def test_duplicada_con_menos_litros_y_sin_lectura(self):
        r = self.evaluar(litros_facturados=200, litros_medidos=None,
                         minutos_desde_carga_previa=15).json()
        self.assertTrue(r["revisar"])

    def test_solo_las_reglas_no_bastan_para_revisar(self):
        # Mismos litros y lectura normales, pero llega 10 min despues de la anterior:
        # lo marcan las reglas y el modelo no. Con una sola senal, no se manda a revisar.
        r = self.evaluar(minutos_desde_carga_previa=10).json()
        self.assertTrue(r["alerta_reglas"])
        self.assertFalse(r["atipica"])
        self.assertFalse(r["revisar"])

    def test_sin_lectura_de_telemetria_se_acepta(self):
        cuerpo = {k: v for k, v in NORMAL.items() if k != "litros_medidos"}
        self.assertEqual(self.cliente.post("/evaluar", json=cuerpo).status_code, 200)

    def test_carga_duplicada_la_marcan_las_reglas(self):
        self.assertTrue(self.evaluar(minutos_desde_carga_previa=10).json()["alerta_reglas"])

    def test_tracto_que_no_estaba_en_el_entrenamiento(self):
        self.assertEqual(self.evaluar(tracto=999).status_code, 200)

    def test_datos_invalidos_devuelven_422(self):
        self.assertEqual(self.evaluar(litros_facturados=-5).status_code, 422)
        self.assertEqual(self.evaluar(nivel_antes_pct=150).status_code, 422)
        self.assertEqual(self.evaluar(fecha="ayer").status_code, 422)
