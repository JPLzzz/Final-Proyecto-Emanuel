#Barrido de parámetros: cambia uno a la vez (mutación, cruce, torneo) y deja lo demás en la base
#Al final corre el reinicio parcial, la mitigación de la lámina 13 (mismo presupuesto)
#Se corre con: python src/barrido.py --datos corpus

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genetico import BASE, RAIZ, ejecutar_config  # noqa: E402

#Las configuraciones: (nombre, qué parámetro cambia, a qué valor)
BARRIDO = [
    ("base", None, None),
    ("mutacion_05", "mutacion", 0.05),
    ("mutacion_20", "mutacion", 0.20),
    ("cruce_60", "cruce", 0.60),
    ("cruce_100", "cruce", 1.00),
    ("torneo_2", "torneo", 2),
    ("torneo_5", "torneo", 5),
]
REINICIO = ("reinicio_parcial", {"reinicio_paciencia": 50, "reinicio_fraccion": 0.5})


#Corre el barrido y el reinicio parcial, y arma la tabla
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba")
    ap.add_argument("--corridas", type=int, default=30)
    args = ap.parse_args()

    resumenes = []
    for nombre, parametro, valor in BARRIDO:
        config = dict(BASE)
        if parametro is not None:
            config[parametro] = valor
        resumenes.append(ejecutar_config(nombre, config, args.datos, corridas=args.corridas))

    nombre, cambios = REINICIO
    config = dict(BASE)
    config.update(cambios)
    resumenes.append(ejecutar_config(nombre, config, args.datos, corridas=args.corridas))

    #Junta todo en una tablita
    with open(RAIZ / "resultados" / args.datos / "genetico" / "barrido.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "mutacion", "cruce", "torneo", "reinicio", "mediana", "minimo", "q1", "q3", "maximo",
                    "tasa_exito", "mediana_cumple"])
        for r in resumenes:
            c = r["configuracion"]
            reinicio = "si" if c["reinicio_paciencia"] > 0 else "no"
            w.writerow([r["nombre"], c["mutacion"], c["cruce"], c["torneo"], reinicio,
                        f"{r['mediana']:.6f}", f"{r['minimo']:.6f}", f"{r['q1']:.6f}", f"{r['q3']:.6f}",
                        f"{r['maximo']:.6f}", f"{r['tasa_exito']:.2f}", r["mediana_cumple_criterio"]])

    print("\nConfiguración        mediana   mínimo    máximo   tasa de éxito")
    for r in resumenes:
        print(f"  {r['nombre']:<18} {r['mediana']:.4f}   {r['minimo']:.4f}   {r['maximo']:.4f}   "
              f"{100 * r['tasa_exito']:.0f}%")


if __name__ == "__main__":
    main()
