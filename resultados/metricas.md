Entrenamiento: 12977 cargas (ene-ago). Prueba: 6563 cargas (sep-dic), 162 anomalias (2.5%).

| Detector | Alertas | Precision | Recall | AP |
|---|---|---|---|---|
| Reglas fijas (linea base) | 367 | 0.36 | 0.81 | - |
| Z-score robusto por tracto (2 % de cargas) | 131 | 0.39 | 0.31 | 0.32 |
| Z-score robusto por tracto (mismas alertas que las reglas) | 367 | 0.16 | 0.36 | 0.32 |
| Isolation Forest (2 % de cargas) | 131 | 0.75 | 0.60 | 0.66 |
| Isolation Forest (mismas alertas que las reglas) | 367 | 0.30 | 0.69 | 0.66 |

Recall por tipo de anomalia (mismo numero de alertas que las reglas):

| Tipo | Reglas fijas (linea base) | Z-score robusto por tracto | Isolation Forest |
|---|---|---|---|
| carga_duplicada | 0.53 | 0.47 | 0.52 |
| facturado_de_mas | 1.00 | 0.44 | 0.70 |
| lejos_de_estacion | 1.00 | 0.00 | 0.97 |
