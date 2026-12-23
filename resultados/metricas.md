Entrenamiento: 12977 cargas (ene-ago). Prueba: 6563 cargas (sep-dic), 130 anomalias (2.0%).

| Detector | Alertas | Precision | Recall | AP |
|---|---|---|---|---|
| Reglas fijas (linea base) | 367 | 0.35 | 1.00 | - |
| Z-score robusto por tracto (2 % de cargas) | 131 | 0.38 | 0.38 | 0.38 |
| Z-score robusto por tracto (mismas alertas que las reglas) | 367 | 0.15 | 0.43 | 0.38 |
| Isolation Forest (2 % de cargas) | 131 | 0.75 | 0.75 | 0.80 |
| Isolation Forest (mismas alertas que las reglas) | 367 | 0.30 | 0.85 | 0.80 |

Recall por tipo de anomalia (mismo numero de alertas que las reglas):

| Tipo | Reglas fijas (linea base) | Z-score robusto por tracto | Isolation Forest |
|---|---|---|---|
| carga_duplicada | 1.00 | 0.88 | 1.00 |
| facturado_de_mas | 1.00 | 0.44 | 0.70 |
| lejos_de_estacion | 1.00 | 0.00 | 0.97 |
