#Remuestreo (bootstrap): armamos 200 corpus parecidos sacando textos al azar con reemplazo
#y volvemos a calificar QWERTY, Dvorak, Colemak, la meta y el teclado ganador
#Si nada cambia, el corpus alcanza. Se corre con: python src/remuestreo.py --datos corpus

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402
from rapido import CASTIGO, COSTO, esfuerzo_rapido  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


#Saca las frecuencias finales (0.5 académico + 0.5 informal) de unos textos
def frecuencias(letras, pares, mitades, cuales):
    fs = []
    bs = []
    for m in ["academico", "informal"]:
        elegidos = [i for i in cuales if mitades[i] == m]
        L = letras[elegidos].sum(axis=0)
        P = pares[elegidos].sum(axis=0)
        fs.append(L / L.sum())
        bs.append(P / P.sum())
    return np.mean(fs, axis=0), np.mean(bs, axis=0)


#Califica un teclado con unas frecuencias
def E(pos, f, b):
    return esfuerzo_rapido(np.array(pos, dtype=np.int64), f, b, COSTO, CASTIGO)


#Hace los 200 remuestreos de cada forma y guarda los resultados
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="corpus")
    ap.add_argument("--veces", type=int, default=200)
    args = ap.parse_args()

    z = np.load(RAIZ / "datos" / args.datos / "por_texto.npz")
    letras, pares, mitades = z["letras"], z["pares"], z["mitad"]
    aca = [i for i in range(len(mitades)) if mitades[i] == "academico"]
    inf = [i for i in range(len(mitades)) if mitades[i] == "informal"]

    #El teclado ganador (el mejor de las 30 corridas base) y el de la corrida mediana
    corridas = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((RAIZ / "resultados" / args.datos / "genetico" / "base").glob("corrida_*.json"))]
    corridas.sort(key=lambda c: c["esfuerzo"])
    ganador = corridas[0]["pos"]
    mediano = corridas[len(corridas) // 2]["pos"]
    dvorak = [p for _, p in T.dvorak_variantes()]

    resultados = {}
    detalle = {}          #los 200 valores de cada remuestreo (para la gráfica)
    for modo in ["solo_informal", "ambas"]:
        rng = np.random.default_rng(7000)
        filas = []
        for _ in range(args.veces):
            nuevos_inf = list(rng.choice(inf, size=len(inf), replace=True))
            nuevos_aca = list(rng.choice(aca, size=len(aca), replace=True)) if modo == "ambas" else aca
            f, b = frecuencias(letras, pares, mitades, nuevos_aca + nuevos_inf)
            q = E(T.QWERTY, f, b)
            d = min(E(p, f, b) for p in dvorak)
            c = E(T.COLEMAK, f, b)
            meta = min(d, c, 0.8 * q)
            g = E(ganador, f, b)
            m = E(mediano, f, b)
            filas.append({"qwerty": q, "dvorak": d, "colemak": c, "meta": meta, "ganador": g, "mediano": m,
                          "orden_qwerty_peor": q > d and q > c, "dvorak_mejor_que_colemak": d < c,
                          "ganador_cumple": g < meta, "mediano_cumple": m < meta})
        r = {}
        for clave in ["qwerty", "dvorak", "colemak", "meta", "ganador", "mediano"]:
            v = np.array([x[clave] for x in filas])
            r[clave] = {"p2.5": float(np.percentile(v, 2.5)), "mediana": float(np.median(v)),
                        "p97.5": float(np.percentile(v, 97.5))}
        for clave in ["orden_qwerty_peor", "dvorak_mejor_que_colemak", "ganador_cumple", "mediano_cumple"]:
            r["pct_" + clave] = 100 * float(np.mean([x[clave] for x in filas]))
        margen = np.array([x["mediano"] / x["meta"] - 1 for x in filas])
        r["margen_mediano_vs_meta_pct"] = {"peor": 100 * float(margen.max()), "mediana": 100 * float(np.median(margen))}
        resultados[modo] = r
        for clave in ["meta", "mediano", "ganador", "qwerty", "dvorak", "colemak"]:
            detalle[f"{modo}_{clave}"] = np.array([x[clave] for x in filas])

        print(f"\nRemuestreo {modo} ({args.veces} veces). Rango del 95% (de 2.5% a 97.5%):")
        for clave, nombre in [("qwerty", "QWERTY"), ("dvorak", "Dvorak"), ("colemak", "Colemak"),
                              ("meta", "Meta"), ("mediano", "Teclado de la corrida mediana"),
                              ("ganador", "Teclado ganador")]:
            print(f"  {nombre:<30} {r[clave]['p2.5']:.4f} a {r[clave]['p97.5']:.4f}")
        print(f"  QWERTY peor que Dvorak y Colemak en {r['pct_orden_qwerty_peor']:.0f}%; "
              f"Dvorak mejor que Colemak en {r['pct_dvorak_mejor_que_colemak']:.0f}%")
        print(f"  El teclado de la corrida mediana cumple la meta en {r['pct_mediano_cumple']:.0f}%; "
              f"el ganador en {r['pct_ganador_cumple']:.0f}%")
        print(f"  Margen del teclado mediano contra la meta: mediana {r['margen_mediano_vs_meta_pct']['mediana']:+.1f}%, "
              f"el peor caso {r['margen_mediano_vs_meta_pct']['peor']:+.1f}%")

    (RAIZ / "resultados" / args.datos / "remuestreo.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(RAIZ / "resultados" / args.datos / "remuestreo.npz", **detalle)


if __name__ == "__main__":
    main()
