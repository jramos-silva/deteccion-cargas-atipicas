"""Genera los datos, compara los detectores y guarda tabla y grafico en resultados/."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cargas_atipicas.datos import generar
from cargas_atipicas.evaluacion import comparar

SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")


def main():
    os.makedirs(SALIDA, exist_ok=True)
    df = generar()
    df.to_csv(os.path.join(SALIDA, "cargas_sinteticas.csv"), index=False)
    tabla, curvas, por_tipo = comparar(df, pd.Timestamp("2025-09-01"))

    a = tabla.attrs
    lineas = [f"Entrenamiento: {a['n_train']} cargas (ene-ago). Prueba: {a['n_test']} cargas "
              f"(sep-dic), {a['anomalias_test']} anomalias ({a['anomalias_test'] / a['n_test']:.1%}).", "",
              "| Detector | Alertas | Precision | Recall | AP |", "|---|---|---|---|---|"]
    for _, f in tabla.iterrows():
        ap = "-" if pd.isna(f["AP"]) else f"{f['AP']:.2f}"
        lineas.append(f"| {f['detector']} | {f['alertas']} | {f['precision']:.2f} | {f['recall']:.2f} | {ap} |")
    lineas += ["", "Recall por tipo de anomalia (mismo numero de alertas que las reglas):", "",
               "| Tipo | " + " | ".join(por_tipo.columns) + " |",
               "|---|" + "---|" * len(por_tipo.columns)]
    for tipo, f in por_tipo.iterrows():
        lineas.append(f"| {tipo} | " + " | ".join(f"{v:.2f}" for v in f) + " |")
    texto = "\n".join(lineas)
    with open(os.path.join(SALIDA, "metricas.md"), "w", encoding="utf-8") as fh:
        fh.write(texto + "\n")
    print(texto)

    fig, ax = plt.subplots(figsize=(6, 4))
    for nombre, (p, r) in curvas.items():
        ax.plot(r, p, label=nombre.replace("Z-score robusto", "Robust z-score").replace("Reglas fijas", "Fixed rules"))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve (test period)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "precision_recall.png"), dpi=130)


if __name__ == "__main__":
    main()
