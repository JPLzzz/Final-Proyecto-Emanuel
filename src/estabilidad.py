#Estabilidad: mete los textos uno por uno al azar y ve cuánto se mueven las frecuencias
#Si la curva se aplana cerca de 0, ya alcanza el corpus. Se hace para todo junto y para cada mitad
#Se corre con: python src/estabilidad.py --datos corpus

import argparse
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent


#Junta los conteos en frecuencias (cada mitad pesa lo mismo)
def combinar(letras_por_mitad, pares_por_mitad):
    fs = []
    bs = []
    for mitad in letras_por_mitad:
        if letras_por_mitad[mitad].sum() > 0:
            fs.append(letras_por_mitad[mitad] / letras_por_mitad[mitad].sum())
            bs.append(pares_por_mitad[mitad] / pares_por_mitad[mitad].sum())
    return np.mean(fs, axis=0), np.mean(bs, axis=0)


#Saca las curvas de estabilidad de un grupo de textos
def curvas(letras, pares, mitades, ordenes, rng):
    n = len(letras)
    todas_L = {}
    todas_P = {}
    for m in sorted(set(mitades)):
        todas_L[m] = letras[mitades == m].sum(axis=0)
        todas_P[m] = pares[mitades == m].sum(axis=0)
    f_final, b_final = combinar(todas_L, todas_P)

    acumuladas = np.zeros((ordenes, n))
    cambio_letras = np.zeros((ordenes, n))
    cambio_pares = np.zeros((ordenes, n))
    for r in range(ordenes):
        orden = rng.permutation(n)
        L = {m: np.zeros_like(todas_L[m]) for m in todas_L}
        P = {m: np.zeros_like(todas_P[m]) for m in todas_P}
        total = 0
        for paso in range(n):
            t = orden[paso]
            L[mitades[t]] += letras[t]
            P[mitades[t]] += pares[t]
            total += letras[t].sum()
            f, b = combinar(L, P)
            acumuladas[r, paso] = total
            cambio_letras[r, paso] = 100 * np.max(np.abs(f - f_final))
            cambio_pares[r, paso] = 100 * 0.5 * np.sum(np.abs(b - b_final))
    return acumuladas, cambio_letras, cambio_pares


#Saca las curvas de estabilidad de cada grupo y las guarda
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba")
    ap.add_argument("--ordenes", type=int, default=20, help="cuántos órdenes aleatorios")
    ap.add_argument("--semilla", type=int, default=5000)
    args = ap.parse_args()

    z = np.load(RAIZ / "datos" / args.datos / "por_texto.npz")
    letras, pares, mitades = z["letras"], z["pares"], z["mitad"]

    #Qué grupos medimos: todo junto y cada mitad que tenga textos
    grupos = [("combinado", np.ones(len(letras), dtype=bool))]
    for m in ["academico", "informal"]:
        if np.sum(mitades == m) > 0:
            grupos.append((m, mitades == m))

    guardar = {}
    for nombre, cuales in grupos:
        rng = np.random.default_rng(args.semilla)
        acum, cl, cp = curvas(letras[cuales], pares[cuales], mitades[cuales], args.ordenes, rng)
        guardar[f"{nombre}_letras_acumuladas"] = acum
        guardar[f"{nombre}_cambio_letras_pp"] = cl
        guardar[f"{nombre}_cambio_pares_pct"] = cp
        n = len(acum[0])
        print(f"\n{nombre}: {n} textos, {int(acum[0, -1]):,} letras, {args.ordenes} órdenes aleatorios")
        print("  textos   letras (mediana)   cambio máx. letras   distancia pares   (contra el total de este grupo)")
        for paso in sorted({0, n // 4 - 1, n // 2 - 1, 3 * n // 4 - 1, n - 3, n - 2} - {-1}):
            if 0 <= paso < n:
                print(f"  {paso + 1:6d}   {np.median(acum[:, paso]):>14,.0f}   {np.median(cl[:, paso]):>14.3f} pp"
                      f"   {np.median(cp[:, paso]):>12.2f} %")

    guardar["grupos"] = np.array([g for g, _ in grupos])
    (RAIZ / "resultados" / args.datos).mkdir(parents=True, exist_ok=True)
    np.savez(RAIZ / "resultados" / args.datos / "estabilidad.npz", **guardar)


if __name__ == "__main__":
    main()
