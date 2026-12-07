#El algoritmo genético: cada teclado son 135 bits (27 genes de 5 bits, uno por letra)
#Por generación: 2 élites + 998 hijos (torneo, cruce de un punto, reparación, mutación)
#Se corre con: python src/genetico.py --datos corpus (30 corridas con la configuración base)

import argparse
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
BITS = 5
GENES = 27
LARGO = GENES * BITS   #135

#Configuración base (decisión nuestra): torneo 3, cruce 80%, mutación 10%
BASE = {"poblacion": 1000, "generaciones": 1000, "cruce": 0.8, "mutacion": 0.1, "torneo": 3, "elites": 2,
        "reinicio_paciencia": 0, "reinicio_fraccion": 0.0}


#Piezas del genético (compiladas con Numba)

#135 bits a 27 posiciones (cada bloque de 5 bits es un número)
@njit(cache=True)
def decodificar_nb(bits, pos):
    for g in range(GENES):
        valor = 0
        for k in range(BITS):
            valor = valor * 2 + bits[BITS * g + k]
        pos[g] = valor


#27 posiciones a 135 bits (el bit más grande va primero)
@njit(cache=True)
def codificar_nb(pos, bits):
    for g in range(GENES):
        valor = pos[g]
        for k in range(BITS - 1, -1, -1):
            bits[BITS * g + k] = valor % 2
            valor = valor // 2


#Repara un hijo después del cruce: las letras con posición repetida o inválida (27 a 31)
#se quedan pendientes, y las posiciones libres se les reparten al azar
#Regresa cuántas letras tuvo que mover
@njit(cache=True)
def reparar(bits):
    pos = np.zeros(GENES, dtype=np.int64)
    decodificar_nb(bits, pos)
    usada = np.zeros(GENES, dtype=np.bool_)
    pendientes = np.zeros(GENES, dtype=np.int64)
    n_pendientes = 0
    for letra in range(GENES):
        p = pos[letra]
        if p < GENES and not usada[p]:
            usada[p] = True
        else:
            pendientes[n_pendientes] = letra
            n_pendientes += 1
    if n_pendientes == 0:
        return 0
    libres = np.zeros(n_pendientes, dtype=np.int64)
    n_libres = 0
    for p in range(GENES):
        if not usada[p]:
            libres[n_libres] = p
            n_libres += 1
    np.random.shuffle(libres)
    for k in range(n_pendientes):
        pos[pendientes[k]] = libres[k]
    codificar_nb(pos, bits)
    return n_pendientes


#Torneo: saca k teclados al azar y gana el de menor esfuerzo
#Se sacan con reemplazo, como papelitos que regresas a la bolsa
@njit(cache=True)
def torneo(E, k):
    ganador = np.random.randint(0, E.shape[0])
    for _ in range(k - 1):
        otro = np.random.randint(0, E.shape[0])
        if E[otro] < E[ganador]:
            ganador = otro
    return ganador


#Cruce de un punto, cortando SOLO entre genes (26 cortes posibles):
#izquierda del padre 1 y derecha del padre 2. Regresa dónde cortó
@njit(cache=True)
def cruce_un_punto(padre1, padre2, hijo):
    corte = np.random.randint(1, GENES)       #de 1 a 26
    for i in range(LARGO):
        if i < BITS * corte:
            hijo[i] = padre1[i]
        else:
            hijo[i] = padre2[i]
    return corte


#Mutación: intercambia las posiciones de dos letras distintas (sus bloques de 5 bits)
@njit(cache=True)
def mutar(bits):
    a = np.random.randint(0, GENES)
    b = np.random.randint(0, GENES - 1)
    if b >= a:
        b += 1                                 #así b nunca es igual a a
    for k in range(BITS):
        temp = bits[BITS * a + k]
        bits[BITS * a + k] = bits[BITS * b + k]
        bits[BITS * b + k] = temp


#Una corrida completa. Nunca se pasa del presupuesto (999,000 evaluaciones en la base)
#Si paciencia > 0, hace reinicio parcial: cambia la parte peor por teclados al azar (élites a salvo)
#Regresa el mejor, su esfuerzo, las curvas por generación, evaluaciones, reinicios y generaciones
@njit(cache=True)
def correr(f, b, costo, castigo, semilla, poblacion, generaciones, pc, pm, k, elites, paciencia, fraccion):
    np.random.seed(semilla)
    pob = np.zeros((poblacion, LARGO), dtype=np.uint8)
    nueva = np.zeros((poblacion, LARGO), dtype=np.uint8)
    E = np.zeros(poblacion)
    E_nueva = np.zeros(poblacion)
    pos = np.zeros(GENES, dtype=np.int64)
    curva_mejor = np.full(generaciones + 1, np.nan)
    curva_promedio = np.full(generaciones + 1, np.nan)
    curva_evals = np.zeros(generaciones + 1, dtype=np.int64)
    presupuesto = poblacion + generaciones * (poblacion - elites)

    #Generación 0: teclados válidos al azar
    for i in range(poblacion):
        inicial = np.random.permutation(GENES)
        codificar_nb(inicial, pob[i])
        E[i] = esfuerzo_rapido(inicial, f, b, costo, castigo)
    evaluaciones = poblacion
    curva_mejor[0] = E.min()
    curva_promedio[0] = E.mean()
    curva_evals[0] = evaluaciones
    mejor_hasta_ahora = E.min()
    sin_mejorar = 0
    reinicios = 0
    g = 0

    while True:
        #Reinicio parcial (solo si está activado y si cabe en el presupuesto)
        if paciencia > 0 and sin_mejorar >= paciencia:
            n_nuevos = int(fraccion * poblacion)
            if evaluaciones + n_nuevos + (poblacion - elites) <= presupuesto:
                orden = np.argsort(E)
                for j in range(poblacion - n_nuevos, poblacion):
                    nuevo = np.random.permutation(GENES)
                    codificar_nb(nuevo, pob[orden[j]])
                    E[orden[j]] = esfuerzo_rapido(nuevo, f, b, costo, castigo)
                    evaluaciones += 1
                reinicios += 1
            sin_mejorar = 0
        #Si ya no cabe otra generación completa en el presupuesto, se acaba
        if evaluaciones + (poblacion - elites) > presupuesto:
            break
        g += 1
        #Élites: los mejores pasan sin cambios
        orden = np.argsort(E)
        for e in range(elites):
            nueva[e] = pob[orden[e]]
            E_nueva[e] = E[orden[e]]
        #Hijos
        for i in range(elites, poblacion):
            p1 = torneo(E, k)
            p2 = torneo(E, k)
            if np.random.random() < pc:
                cruce_un_punto(pob[p1], pob[p2], nueva[i])
                reparar(nueva[i])
            else:
                nueva[i] = pob[p1]                  #sin cruce: copia del padre 1
            if np.random.random() < pm:
                mutar(nueva[i])
            decodificar_nb(nueva[i], pos)
            E_nueva[i] = esfuerzo_rapido(pos, f, b, costo, castigo)
            evaluaciones += 1
        #Reemplazo generacional: la población nueva pasa a ser la actual
        pob, nueva = nueva, pob
        E, E_nueva = E_nueva, E
        curva_mejor[g] = E.min()
        curva_promedio[g] = E.mean()
        curva_evals[g] = evaluaciones
        #Cuenta cuántas generaciones lleva sin mejorar (para el reinicio)
        if E.min() < mejor_hasta_ahora:
            mejor_hasta_ahora = E.min()
            sin_mejorar = 0
        else:
            sin_mejorar += 1

    mejor = np.argmin(E)
    return (pob[mejor].copy(), E[mejor], curva_mejor, curva_promedio, curva_evals,
            evaluaciones, reinicios, g)


#Correr 30 veces una configuración y guardar todo

#Lee las frecuencias y la meta de éxito
def cargar(datos):
    z = np.load(RAIZ / "datos" / datos / "frecuencias.npz")
    meta = json.loads((RAIZ / "resultados" / datos / "meta_exito.json").read_text(encoding="utf-8"))
    return z["f"], z["b"], meta


#¿UN esfuerzo cumple la meta presentada? Menor que Dvorak y Colemak, y máximo 80% de QWERTY
def cumple(e, meta):
    return e < meta["dvorak_mejor"] and e < meta["colemak"] and e <= 0.8 * meta["qwerty"]


#Corre una configuración varias veces y guarda cada corrida en su JSON
def ejecutar_config(nombre, config, datos, corridas=30, semilla_inicial=2000):
    f, b, meta = cargar(datos)
    carpeta = RAIZ / "resultados" / datos / "genetico" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    esfuerzos = []
    curvas_mejor = []
    curvas_promedio = []
    curvas_evals = []
    inicio = time.perf_counter()
    for r in range(corridas):
        semilla = semilla_inicial + r
        t0 = time.perf_counter()
        bits, e, c_mejor, c_prom, c_evals, evals, reinicios, gens = correr(
            f, b, COSTO, CASTIGO, semilla, config["poblacion"], config["generaciones"],
            config["cruce"], config["mutacion"], config["torneo"], config["elites"],
            config["reinicio_paciencia"], config["reinicio_fraccion"])
        pos = T.decodificar(list(bits))
        #Doble check con la función original (la lenta)
        assert T.es_valido(pos) and T.esfuerzo(pos, f, b) == e
        corrida = {
            "configuracion": config, "semilla": semilla, "corrida": r + 1,
            "esfuerzo": e, "pos": pos, "letras_por_posicion": "".join(T.letras_en_posiciones(pos)),
            "bits": T.bits_texto(list(bits)), "evaluaciones": int(evals),
            "generaciones_hechas": int(gens), "reinicios": int(reinicios),
            "cumple_criterio": cumple(e, meta), "segundos": time.perf_counter() - t0,
        }
        (carpeta / f"corrida_{r + 1:02d}.json").write_text(json.dumps(corrida, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
        esfuerzos.append(e)
        curvas_mejor.append(c_mejor)
        curvas_promedio.append(c_prom)
        curvas_evals.append(c_evals)
        extra = f"  reinicios {reinicios}" if config["reinicio_paciencia"] > 0 else ""
        print(f"  {nombre} corrida {r + 1:2d}  semilla {semilla}  E = {e:.4f}  "
              f"{'cumple' if corrida['cumple_criterio'] else 'no cumple'}{extra}  ({corrida['segundos']:.1f} s)")

    #Curvas por generación (NaN en las generaciones que no se alcanzaron por los reinicios)
    np.savez(carpeta / "curvas.npz", mejor=np.array(curvas_mejor), promedio=np.array(curvas_promedio),
             evaluaciones=np.array(curvas_evals))
    es = np.array(esfuerzos)
    mediana = float(np.median(es))
    resumen = {
        "nombre": nombre, "configuracion": config, "corridas": corridas,
        "evaluaciones_por_corrida": int(evals),
        "semillas": list(range(semilla_inicial, semilla_inicial + corridas)),
        "mediana": mediana, "minimo": float(es.min()), "maximo": float(es.max()),
        "q1": float(np.percentile(es, 25)), "q3": float(np.percentile(es, 75)),
        "tasa_exito": float(np.mean([cumple(e, meta) for e in es])),
        "mediana_cumple_criterio": cumple(mediana, meta),
        "meta": meta, "segundos_total": time.perf_counter() - inicio,
    }
    (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


#Corre las 30 corridas de la configuración base e imprime el resumen
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba", help="subcarpeta de datos/ con frecuencias.npz")
    ap.add_argument("--corridas", type=int, default=30)
    ap.add_argument("--generaciones", type=int, default=BASE["generaciones"])
    args = ap.parse_args()

    config = dict(BASE)
    config["generaciones"] = args.generaciones
    r = ejecutar_config("base", config, args.datos, corridas=args.corridas)
    m = r["meta"]
    print(f"\nGenético base ({r['corridas']} corridas, {r['evaluaciones_por_corrida']:,} evaluaciones cada una):")
    print(f"  mediana {r['mediana']:.4f}  mínimo {r['minimo']:.4f}  máximo {r['maximo']:.4f}  "
          f"Q1 {r['q1']:.4f}  Q3 {r['q3']:.4f}")
    print(f"  tasa de éxito {100 * r['tasa_exito']:.0f}%   ¿la mediana cumple el criterio? {r['mediana_cumple_criterio']}")
    print(f"  (QWERTY {m['qwerty']:.4f}, Dvorak {m['dvorak_mejor']:.4f}, Colemak {m['colemak']:.4f}, "
          f"80% QWERTY {0.8 * m['qwerty']:.4f})   tiempo total {r['segundos_total']:.0f} s")


if __name__ == "__main__":
    main()
