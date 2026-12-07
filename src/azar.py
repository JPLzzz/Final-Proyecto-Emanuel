#Línea base del azar: hace 1,000,000 de teclados al azar y se queda con el mejor
#Lo repetimos 30 veces con semillas distintas para comparar 30 contra 30 con el genético
#Se corre con: python src/azar.py --datos corpus (guarda todo en resultados/<datos>/azar/)

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402
from rapido import CASTIGO, COSTO, esfuerzo_rapido  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


#Hace n teclados al azar y se queda con el mejor
#Cada "cada" teclados anota el mejor que lleva, para la curva
@njit(cache=True)
def mejor_al_azar(n, semilla, f, b, costo, castigo, cada):
    np.random.seed(semilla)
    mejor_e = 1e300
    mejor = np.zeros(27, dtype=np.int64)
    curva = np.zeros(n // cada)
    for i in range(n):
        pos = np.random.permutation(27)          #un teclado válido al azar
        e = esfuerzo_rapido(pos, f, b, costo, castigo)
        if e < mejor_e:
            mejor_e = e
            mejor[:] = pos
        if (i + 1) % cada == 0:
            curva[(i + 1) // cada - 1] = mejor_e
    return mejor, mejor_e, curva


#Corre las 30 repeticiones del azar y guarda todo
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba", help="subcarpeta de datos/ con frecuencias.npz")
    ap.add_argument("--teclados", type=int, default=1_000_000, help="teclados por repetición")
    ap.add_argument("--repeticiones", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=1000, help="semilla de la primera repetición")
    args = ap.parse_args()

    z = np.load(RAIZ / "datos" / args.datos / "frecuencias.npz")
    f, b = z["f"], z["b"]
    salida = RAIZ / "resultados" / args.datos / "azar"
    salida.mkdir(parents=True, exist_ok=True)
    cada = 1000

    filas = []
    curvas = []
    inicio = time.perf_counter()
    for r in range(args.repeticiones):
        semilla = args.semilla + r
        mejor, mejor_e, curva = mejor_al_azar(args.teclados, semilla, f, b, COSTO, CASTIGO, cada)
        #Doble check: el esfuerzo guardado tiene que salir igual con la función original
        assert T.es_valido(list(mejor)) and T.esfuerzo(list(mejor), f, b) == mejor_e
        filas.append([r + 1, semilla, mejor_e, "".join(T.letras_en_posiciones(mejor)), list(map(int, mejor))])
        curvas.append(curva)
        print(f"  repetición {r + 1:2d}  semilla {semilla}  mejor E = {mejor_e:.4f}")
    segundos = time.perf_counter() - inicio

    with open(salida / "azar.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["repeticion", "semilla", "esfuerzo", "letras_por_posicion", "pos"])
        for fila in filas:
            w.writerow([fila[0], fila[1], f"{fila[2]:.10f}", fila[3], " ".join(map(str, fila[4]))])
    np.savez(salida / "curvas.npz", curvas=np.array(curvas),
             evaluaciones=np.arange(1, len(curvas[0]) + 1) * cada)

    es = np.array([fila[2] for fila in filas])
    resumen = {
        "teclados_por_repeticion": args.teclados, "repeticiones": args.repeticiones,
        "semillas": [fila[1] for fila in filas],
        "mediana": float(np.median(es)), "minimo": float(es.min()), "maximo": float(es.max()),
        "q1": float(np.percentile(es, 25)), "q3": float(np.percentile(es, 75)),
        "segundos_total": segundos,
    }
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    mejor = filas[int(np.argmin(es))]
    print(f"\nAzar ({args.repeticiones} x {args.teclados:,}): mediana {resumen['mediana']:.4f}, "
          f"mínimo {resumen['minimo']:.4f}, máximo {resumen['maximo']:.4f}  ({segundos:.1f} s)")
    print("Mejor teclado del azar:")
    print("   " + T.dibujo_texto(mejor[4]).replace("\n", "\n   "))


if __name__ == "__main__":
    main()
