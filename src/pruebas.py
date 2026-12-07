#Pruebas del modelo: que haga lo que presentamos (HOLA = 11, SOL = 8, bits, etc.)
#Se corre con: python src/pruebas.py

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402


#Frecuencias de una sola palabra: 1 por cada letra y 1 por cada par (como HOLA y SOL)
def frec_de_palabra(palabra):
    f = np.zeros(T.N)
    b = np.zeros((T.N, T.N))
    numeros = []
    for c in palabra.upper():
        numeros.append(T.IDX[c])
    for i in numeros:
        f[i] += 1
    for k in range(len(numeros) - 1):
        b[numeros[k], numeros[k + 1]] += 1
    return f, b


#Imprime si una prueba pasó o falló
def revisar(nombre, cond):
    if cond:
        print("OK     " + nombre)
    else:
        print("FALLA  " + nombre)
    return cond


#Corre todas las pruebas del modelo
def main():
    ok = True

    #Para encontrar la tecla por su nombre (por ejemplo "H" es la 15)
    pos = {}
    for p in range(T.N):
        pos[T.TECLA[p]] = p

    #1. Tablas de costo y castigo
    costos = [T.COSTO[pos[k]] for k in "HOBAQZ"]
    ok &= revisar("costos de H O B A Q Z = 1 2 3 2 3 4", costos == [1, 2, 3, 2, 3, 4])
    ok &= revisar("castigo de R y luego T = 3 (mismo índice, misma fila)", T.CASTIGO[pos["R"]][pos["T"]] == 3)
    ok &= revisar("castigo de R y luego V = 5 (mismo índice, salta 2 filas)", T.CASTIGO[pos["R"]][pos["V"]] == 5)
    ok &= revisar("castigo de L y luego L = 3 (misma tecla)", T.CASTIGO[pos["L"]][pos["L"]] == 3)
    simetrico = True
    for p in range(T.N):
        for q in range(T.N):
            if T.CASTIGO[p][q] != T.CASTIGO[q][p]:
                simetrico = False
    ok &= revisar("el castigo es igual en los dos sentidos", simetrico)

    #2. HOLA = 11 y SOL = 8 en QWERTY
    for palabra, esperado in [("HOLA", 11), ("SOL", 8)]:
        f, b = frec_de_palabra(palabra)
        e = T.esfuerzo(T.QWERTY, f, b)
        ok &= revisar(f"{palabra} en QWERTY = {esperado} (dio {e:g})", e == esperado)

    #3. Teclados de referencia válidos
    ok &= revisar("QWERTY válido", T.es_valido(T.QWERTY))
    ok &= revisar("Colemak válido", T.es_valido(T.COLEMAK))
    variantes = T.dvorak_variantes()
    todas_validas = True
    distintas = set()
    for _, p in variantes:
        if not T.es_valido(p):
            todas_validas = False
        distintas.add(tuple(p))
    ok &= revisar("24 variantes de Dvorak, todas válidas y distintas",
                  len(variantes) == 24 and todas_validas and len(distintas) == 24)

    #4. Codificación de 135 bits
    esperado = dict(A=10, B=24, C=22, D=12, E=2, F=13, G=14, H=15, I=7, J=16, K=17, L=18, M=26, N=25,
                    Ñ=19, O=8, P=9, Q=0, R=3, S=11, T=4, U=6, V=23, W=1, X=21, Y=5, Z=20)
    igual = True
    for letra, p in esperado.items():
        if T.QWERTY[T.IDX[letra]] != p:
            igual = False
    ok &= revisar("QWERTY codificado según la especificación", igual)
    bits = T.codificar(T.QWERTY)
    ok &= revisar("son 135 bits", len(bits) == 135)
    ok &= revisar("QWERTY empieza 01010 11000 10110 01100 00010",
                  T.bits_texto(bits).startswith("01010 11000 10110 01100 00010"))

    #Ida y vuelta con 10,000 teclados al azar
    random.seed(0)
    ida_vuelta = True
    for _ in range(10_000):
        teclado = list(range(T.N))
        random.shuffle(teclado)
        if T.decodificar(T.codificar(teclado)) != teclado:
            ida_vuelta = False
    ok &= revisar("codificar y decodificar 10,000 teclados al azar: ida y vuelta sin cambios", ida_vuelta)

    if ok:
        print("\nTODO BIEN")
        return 0
    print("\nHAY FALLAS")
    return 1


if __name__ == "__main__":
    sys.exit(main())
