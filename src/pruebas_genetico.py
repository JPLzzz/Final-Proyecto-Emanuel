#Pruebas de las piezas del genético, antes de confiar en sus resultados
#Se corre con: python src/pruebas_genetico.py

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import genetico as G  # noqa: E402
import teclado as T  # noqa: E402
from rapido import CASTIGO, COSTO  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


#Imprime si una prueba pasó o falló
def revisar(nombre, cond):
    if cond:
        print("OK     " + nombre)
    else:
        print("FALLA  " + nombre)
    return cond


#Hace un teclado válido al azar, ya en bits
def bits_al_azar(rng):
    bits = np.zeros(G.LARGO, dtype=np.uint8)
    G.codificar_nb(rng.permutation(27), bits)
    return bits


#Decodifica en Python (más cómodo para revisar)
def a_pos(bits):
    pos = np.zeros(27, dtype=np.int64)
    G.decodificar_nb(bits, pos)
    return list(pos)


#Corre todas las pruebas del genético
def main():
    ok = True
    rng = np.random.default_rng(42)

    #1. Codificar y decodificar de Numba = los de teclado.py
    iguales = True
    for _ in range(2000):
        perm = rng.permutation(27)
        bits = np.zeros(G.LARGO, dtype=np.uint8)
        G.codificar_nb(perm, bits)
        if list(bits) != T.codificar(perm) or a_pos(bits) != list(perm):
            iguales = False
    ok &= revisar("codificar/decodificar de Numba = los de teclado.py (2,000 teclados)", iguales)

    #2. Cruce: corta solo entre genes, izquierda del padre 1 y derecha del padre 2
    np.random.seed(1)
    bien = True
    cortes = set()
    for _ in range(5000):
        p1 = bits_al_azar(rng)
        p2 = bits_al_azar(rng)
        hijo = np.zeros(G.LARGO, dtype=np.uint8)
        corte = G.cruce_un_punto(p1, p2, hijo)
        cortes.add(corte)
        g1, g2, gh = a_pos(p1), a_pos(p2), a_pos(hijo)
        if gh[:corte] != g1[:corte] or gh[corte:] != g2[corte:]:
            bien = False
    ok &= revisar("cruce: cada gen del hijo viene completo del padre 1 (izquierda) o del 2 (derecha)", bien)
    ok &= revisar(f"cruce: salen los 26 cortes posibles (salieron {len(cortes)}, de {min(cortes)} a {max(cortes)})",
                  cortes == set(range(1, 27)))

    #3. Reparación de 10,000 hijos de cruce
    np.random.seed(2)
    validos = 0
    reparados = 0
    respeta = True
    for _ in range(10_000):
        p1 = bits_al_azar(rng)
        p2 = bits_al_azar(rng)
        hijo = np.zeros(G.LARGO, dtype=np.uint8)
        G.cruce_un_punto(p1, p2, hijo)
        antes = a_pos(hijo)
        movidas = G.reparar(hijo)
        despues = a_pos(hijo)
        if T.es_valido(despues):
            validos += 1
        if movidas > 0:
            reparados += 1
        #La reparación solo debe mover letras repetidas: la primera vez que sale una posición se queda
        vistas = set()
        for letra in range(27):
            if antes[letra] not in vistas:
                vistas.add(antes[letra])
                if despues[letra] != antes[letra]:
                    respeta = False
    ok &= revisar(f"reparar 10,000 hijos de cruce: {validos} válidos (27 posiciones distintas de 0 a 26); "
                  f"{reparados} necesitaban reparación", validos == 10_000)
    ok &= revisar("la reparación no mueve las letras que ya estaban bien", respeta)

    #4. Reparación de 10,000 cadenas de 135 bits al azar (con valores 27 a 31 inválidos)
    validos = 0
    fuera = 0
    for _ in range(10_000):
        bits = rng.integers(0, 2, G.LARGO).astype(np.uint8)
        fuera += sum(1 for p in a_pos(bits) if p > 26)
        G.reparar(bits)
        if T.es_valido(a_pos(bits)):
            validos += 1
    ok &= revisar(f"reparar 10,000 cadenas de bits al azar: {validos} válidas ({fuera:,} genes traían 27 a 31)",
                  validos == 10_000)

    #5. Las posiciones libres se reparten al azar (no siempre igual)
    np.random.seed(3)
    repetida = np.zeros(G.LARGO, dtype=np.uint8)
    G.codificar_nb(np.zeros(27, dtype=np.int64), repetida)     #las 27 letras en la posición 0
    resultados = set()
    for _ in range(200):
        copia = repetida.copy()
        G.reparar(copia)
        resultados.add(tuple(a_pos(copia)))
    ok &= revisar(f"las posiciones libres se reparten al azar ({len(resultados)} formas distintas en 200 intentos)",
                  len(resultados) > 150)

    #6. Mutación: sigue siendo válido y cambian exactamente 2 letras
    np.random.seed(4)
    bien = True
    for _ in range(5000):
        bits = bits_al_azar(rng)
        antes = a_pos(bits)
        G.mutar(bits)
        despues = a_pos(bits)
        cambiadas = sum(1 for i in range(27) if antes[i] != despues[i])
        if not T.es_valido(despues) or cambiadas != 2:
            bien = False
    ok &= revisar("mutación: 5,000 teclados siguen válidos y cambian exactamente 2 letras", bien)

    #7. Torneo: gana el de menor esfuerzo. Con 50 teclados y k = 500 sorteos (con reemplazo),
    #la probabilidad de que el mejor nunca salga es 0.98^500, o sea 0.004%
    np.random.seed(5)
    E = rng.random(50)
    gana_mejor = sum(1 for _ in range(1000) if G.torneo(E, 500) == int(np.argmin(E)))
    ok &= revisar(f"torneo: con k grande casi siempre gana el mejor ({gana_mejor}/1000)", gana_mejor >= 995)
    #Y con k = 1 no hay competencia: sale cualquiera (el mejor solo ~1 de cada 50 veces)
    gana_k1 = sum(1 for _ in range(5000) if G.torneo(E, 1) == int(np.argmin(E)))
    ok &= revisar(f"torneo: con k = 1 el mejor sale como cualquiera ({gana_k1}/5000, se esperan ~100)",
                  40 < gana_k1 < 180)

    #8. Corrida chica: élites, número de evaluaciones y que se pueda repetir con la misma semilla
    z = np.load(RAIZ / "datos" / "prueba" / "frecuencias.npz")
    f, b = z["f"], z["b"]
    r1 = G.correr(f, b, COSTO, CASTIGO, 77, 200, 50, 0.8, 0.1, 3, 2, 0, 0.0)
    r2 = G.correr(f, b, COSTO, CASTIGO, 77, 200, 50, 0.8, 0.1, 3, 2, 0, 0.0)
    bits, e, curva, _, _, evals, _, _ = r1
    ok &= revisar("con élites el mejor nunca empeora entre generaciones", bool(np.all(np.diff(curva) <= 0)))
    ok &= revisar(f"evaluaciones = 200 + 50 x 198 = {200 + 50 * 198} (dio {evals})", evals == 200 + 50 * 198)
    ok &= revisar("el esfuerzo del mejor coincide con esfuerzo() de teclado.py",
                  T.esfuerzo(a_pos(bits), f, b) == e)
    ok &= revisar("misma semilla, mismo resultado", e == r2[1] and np.array_equal(bits, r2[0]))
    ok &= revisar(f"con la configuración base serían 1,000 + 1,000 x 998 = {1000 + 1000 * 998:,} evaluaciones",
                  1000 + 1000 * 998 == 999_000)

    #9. Reinicio parcial: no se pasa del presupuesto, sí reinicia y el mejor nunca empeora
    bits, e, curva, _, c_evals, evals, reinicios, gens = G.correr(
        f, b, COSTO, CASTIGO, 78, 200, 300, 0.8, 0.1, 3, 2, 20, 0.5)
    presupuesto = 200 + 300 * 198
    hechas = curva[: gens + 1]
    ok &= revisar(f"reinicio: {evals:,} evaluaciones, sin pasarse del presupuesto de {presupuesto:,}",
                  evals <= presupuesto)
    ok &= revisar(f"reinicio: sí hubo reinicios ({reinicios}) y por eso caben menos generaciones ({gens} de 300)",
                  reinicios > 0 and gens < 300)
    ok &= revisar("reinicio: el mejor nunca empeora (las élites se conservan)", bool(np.all(np.diff(hechas) <= 0)))
    ok &= revisar("reinicio: el esfuerzo del mejor coincide con esfuerzo() de teclado.py",
                  T.esfuerzo(a_pos(bits), f, b) == e)

    if ok:
        print("\nTODO BIEN")
        return 0
    print("\nHAY FALLAS")
    return 1


if __name__ == "__main__":
    sys.exit(main())
