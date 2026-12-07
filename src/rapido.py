#Versión rápida del esfuerzo, compilada con Numba: mismas cuentas, en el mismo orden,
#pero cientos de veces más rápido. La usan el azar y el genético
#Se corre con: python src/rapido.py (la compara con la lenta y mide el tiempo)

import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent

#Las tablas de costo y castigo como arreglos de NumPy (Numba las necesita así)
COSTO = np.array(T.COSTO, dtype=np.float64)
CASTIGO = np.array(T.CASTIGO, dtype=np.float64)


#Esfuerzo de UN teclado (igual que teclado.esfuerzo)
@njit(cache=True)
def esfuerzo_rapido(pos, f, b, costo, castigo):
    parte1 = 0.0
    for letra in range(27):
        parte1 += f[letra] * costo[pos[letra]]
    parte2 = 0.0
    for l1 in range(27):
        for l2 in range(27):
            parte2 += b[l1, l2] * castigo[pos[l1], pos[l2]]
    return parte1 + parte2


#Esfuerzo de MUCHOS teclados a la vez (una fila por teclado), repartidos entre los núcleos
@njit(parallel=True, cache=True)
def esfuerzo_lote(P, f, b, costo, castigo):
    n = P.shape[0]
    salida = np.zeros(n)
    for i in prange(n):
        salida[i] = esfuerzo_rapido(P[i], f, b, costo, castigo)
    return salida


#Lo mismo pero en un solo núcleo (para comparar justo contra la GPU)
@njit(cache=True)
def esfuerzo_lote_1nucleo(P, f, b, costo, castigo):
    n = P.shape[0]
    salida = np.zeros(n)
    for i in range(n):
        salida[i] = esfuerzo_rapido(P[i], f, b, costo, castigo)
    return salida


#Hace n teclados válidos al azar (cada fila es una permutación de 0 a 26)
def teclados_al_azar(n, semilla):
    rng = np.random.default_rng(semilla)
    P = np.zeros((n, 27), dtype=np.int64)
    for i in range(n):
        P[i] = rng.permutation(27)
    return P


#Compara la versión rápida contra la lenta y mide cuánto tarda
def main():
    datos = sys.argv[1] if len(sys.argv) > 1 else "prueba"
    z = np.load(RAIZ / "datos" / datos / "frecuencias.npz")
    f, b = z["f"], z["b"]

    #1. ¿Da EXACTAMENTE lo mismo que esfuerzo() de teclado.py?
    P = teclados_al_azar(1000, semilla=123)
    rapidos = esfuerzo_lote(P, f, b, COSTO, CASTIGO)
    iguales = 0
    dif_max = 0.0
    for i in range(len(P)):
        lento = T.esfuerzo(list(P[i]), f, b)
        if lento == rapidos[i]:
            iguales += 1
        dif_max = max(dif_max, abs(lento - rapidos[i]))
    print(f"Comparación con esfuerzo(): {iguales} de {len(P)} teclados dan exactamente lo mismo "
          f"(diferencia máxima {dif_max:g})")
    otros = [("QWERTY", T.QWERTY), ("Colemak", T.COLEMAK)]
    for nombre, pos in otros:
        a = T.esfuerzo(pos, f, b)
        r = esfuerzo_rapido(np.array(pos), f, b, COSTO, CASTIGO)
        print(f"  {nombre}: lento {a!r}  rápido {r!r}  iguales: {a == r}")

    #2. ¿Cuánto tarda 1 millón de evaluaciones? (10 lotes de 100,000, hacer los teclados no cuenta)
    lote = teclados_al_azar(100_000, semilla=7)
    esfuerzo_lote_1nucleo(lote[:10], f, b, COSTO, CASTIGO)   #para que Numba compile antes de medir
    inicio = time.perf_counter()
    for _ in range(10):
        esfuerzo_lote_1nucleo(lote, f, b, COSTO, CASTIGO)
    t1 = time.perf_counter() - inicio
    inicio = time.perf_counter()
    for _ in range(10):
        esfuerzo_lote(lote, f, b, COSTO, CASTIGO)
    tn = time.perf_counter() - inicio

    #Contra Python puro: medimos 2,000 teclados y lo escalamos a 1 millón
    inicio = time.perf_counter()
    for i in range(2000):
        T.esfuerzo(list(lote[i]), f, b)
    tp = (time.perf_counter() - inicio) / 2000 * 1_000_000

    print("\n1,000,000 de evaluaciones:")
    print(f"  Python puro (calculado con 2,000): {tp:8.1f} s   ({tp:.1f} µs por teclado)")
    print(f"  Numba, 1 núcleo:                   {t1:8.3f} s   ({t1:.3f} µs por teclado)")
    print(f"  Numba, todos los núcleos:          {tn:8.3f} s   ({tn:.3f} µs por teclado)")
    print(f"  Numba 1 núcleo es {tp / t1:,.0f} veces más rápido que Python puro")


if __name__ == "__main__":
    main()
