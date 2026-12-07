#Instancia chica: las 8 letras más comunes en sus 8 teclas de QWERTY, 8! = 40,320 teclados
#Primero fuerza bruta (el óptimo seguro), luego el genético chico y el azar, 30 veces cada uno
#Se corre con: python src/chica.py --datos corpus

import argparse
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402
from genetico import torneo  # noqa: E402
from rapido import CASTIGO, COSTO, esfuerzo_rapido  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
N8 = 8       #genes
B8 = 3       #bits por gen (8 valores: 000 a 111)


#Califica un acomodo de las 8 letras con la función completa:
#arranca de QWERTY y solo mueve esas 8 letras
@njit(cache=True)
def esfuerzo_chica(perm, letras, ranuras, base, f, b, costo, castigo):
    pos = base.copy()
    for i in range(N8):
        pos[letras[i]] = ranuras[perm[i]]
    return esfuerzo_rapido(pos, f, b, costo, castigo)


#Fuerza bruta: califica todos los acomodos posibles
@njit(cache=True)
def calificar_todos(todas, letras, ranuras, base, f, b, costo, castigo):
    salida = np.zeros(todas.shape[0])
    for i in range(todas.shape[0]):
        salida[i] = esfuerzo_chica(todas[i], letras, ranuras, base, f, b, costo, castigo)
    return salida


#Aquí van los mismos operadores del genético grande, pero con 8 genes de 3 bits

#Bits a genes (cada bloque de 3 bits es un número de 0 a 7)
@njit(cache=True)
def decodificar8(bits, genes):
    for g in range(N8):
        valor = 0
        for k in range(B8):
            valor = valor * 2 + bits[B8 * g + k]
        genes[g] = valor


#Genes a bits
@njit(cache=True)
def codificar8(genes, bits):
    for g in range(N8):
        valor = genes[g]
        for k in range(B8 - 1, -1, -1):
            bits[B8 * g + k] = valor % 2
            valor = valor // 2


#Repara igual que el grande: las repetidas se llevan al azar las posiciones libres
@njit(cache=True)
def reparar8(bits):
    genes = np.zeros(N8, dtype=np.int64)
    decodificar8(bits, genes)
    usada = np.zeros(N8, dtype=np.bool_)
    pendientes = np.zeros(N8, dtype=np.int64)
    n_pend = 0
    for letra in range(N8):
        p = genes[letra]
        if not usada[p]:
            usada[p] = True
        else:
            pendientes[n_pend] = letra
            n_pend += 1
    libres = np.zeros(n_pend, dtype=np.int64)
    n_lib = 0
    for p in range(N8):
        if not usada[p]:
            libres[n_lib] = p
            n_lib += 1
    np.random.shuffle(libres)
    for k in range(n_pend):
        genes[pendientes[k]] = libres[k]
    codificar8(genes, bits)


#Una corrida del genético chico
#Regresa el mejor esfuerzo y en qué evaluación lo encontró
@njit(cache=True)
def correr_chica(letras, ranuras, base, f, b, costo, castigo, semilla, poblacion, generaciones, pc, pm, k, elites):
    np.random.seed(semilla)
    largo = N8 * B8
    pob = np.zeros((poblacion, largo), dtype=np.uint8)
    nueva = np.zeros((poblacion, largo), dtype=np.uint8)
    E = np.zeros(poblacion)
    E_nueva = np.zeros(poblacion)
    genes = np.zeros(N8, dtype=np.int64)
    mejor_e = 1e300
    eval_mejor = 0
    evaluaciones = 0
    for i in range(poblacion):
        inicial = np.random.permutation(N8)
        codificar8(inicial, pob[i])
        E[i] = esfuerzo_chica(inicial, letras, ranuras, base, f, b, costo, castigo)
        evaluaciones += 1
        if E[i] < mejor_e:
            mejor_e = E[i]
            eval_mejor = evaluaciones
    for g in range(generaciones):
        orden = np.argsort(E)
        for e in range(elites):
            nueva[e] = pob[orden[e]]
            E_nueva[e] = E[orden[e]]
        for i in range(elites, poblacion):
            p1 = torneo(E, k)
            p2 = torneo(E, k)
            if np.random.random() < pc:
                corte = np.random.randint(1, N8)       #de 1 a 7, solo entre genes
                for j in range(largo):
                    if j < B8 * corte:
                        nueva[i, j] = pob[p1, j]
                    else:
                        nueva[i, j] = pob[p2, j]
                reparar8(nueva[i])
            else:
                nueva[i] = pob[p1]
            if np.random.random() < pm:
                a = np.random.randint(0, N8)
                c = np.random.randint(0, N8 - 1)
                if c >= a:
                    c += 1
                for j in range(B8):
                    temp = nueva[i, B8 * a + j]
                    nueva[i, B8 * a + j] = nueva[i, B8 * c + j]
                    nueva[i, B8 * c + j] = temp
            decodificar8(nueva[i], genes)
            E_nueva[i] = esfuerzo_chica(genes, letras, ranuras, base, f, b, costo, castigo)
            evaluaciones += 1
            if E_nueva[i] < mejor_e:
                mejor_e = E_nueva[i]
                eval_mejor = evaluaciones
        pob, nueva = nueva, pob
        E, E_nueva = E_nueva, E
    return mejor_e, eval_mejor, evaluaciones


#El azar con el mismo presupuesto: n acomodos al azar y nos quedamos con el mejor
@njit(cache=True)
def azar_chica(letras, ranuras, base, f, b, costo, castigo, semilla, n):
    np.random.seed(semilla)
    mejor_e = 1e300
    for i in range(n):
        perm = np.random.permutation(N8)
        e = esfuerzo_chica(perm, letras, ranuras, base, f, b, costo, castigo)
        if e < mejor_e:
            mejor_e = e
    return mejor_e


#Fuerza bruta, genético chico y azar, y guarda el resumen
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba")
    ap.add_argument("--poblacion", type=int, default=50)
    ap.add_argument("--generaciones", type=int, default=50)
    ap.add_argument("--corridas", type=int, default=30)
    args = ap.parse_args()

    z = np.load(RAIZ / "datos" / args.datos / "frecuencias.npz")
    f, b = z["f"], z["b"]
    salida = RAIZ / "resultados" / args.datos / "chica"
    salida.mkdir(parents=True, exist_ok=True)

    #Escoge las 8 letras más comunes y las 8 teclas que tienen en QWERTY
    letras = np.array(sorted(np.argsort(-f)[:N8]), dtype=np.int64)
    ranuras = np.array([T.QWERTY[l] for l in letras], dtype=np.int64)
    base = np.array(T.QWERTY, dtype=np.int64)
    nombres = [T.LETRAS[l] for l in letras]
    print("Letras:", " ".join(nombres), "  posiciones en QWERTY:", " ".join(T.TECLA[p] for p in ranuras))

    #1. Fuerza bruta
    todas = np.array(list(permutations(range(N8))), dtype=np.int64)
    es = calificar_todos(todas, letras, ranuras, base, f, b, COSTO, CASTIGO)
    i_opt = int(np.argmin(es))
    e_opt = float(es[i_opt])
    empates = int(np.sum(es == e_opt))
    pos_opt = [int(p) for p in base]
    for i in range(N8):
        pos_opt[letras[i]] = int(ranuras[todas[i_opt][i]])
    assert T.esfuerzo(pos_opt, f, b) == e_opt      #comprobado con la función original
    e_qwerty = T.esfuerzo(T.QWERTY, f, b)
    print(f"Fuerza bruta: {len(todas):,} teclados. Óptimo E = {e_opt:.6f} ({empates} teclado(s) con ese valor); "
          f"QWERTY = {e_qwerty:.6f}; peor = {es.max():.6f}")
    print("   " + T.dibujo_texto(pos_opt).replace("\n", "\n   "))

    #2. Genético chico, 30 veces
    cfg = dict(poblacion=args.poblacion, generaciones=args.generaciones, cruce=0.8, mutacion=0.1, torneo=3, elites=2)
    corridas = []
    for r in range(args.corridas):
        semilla = 3000 + r
        e, ev, total = correr_chica(letras, ranuras, base, f, b, COSTO, CASTIGO, semilla, cfg["poblacion"],
                                    cfg["generaciones"], cfg["cruce"], cfg["mutacion"], cfg["torneo"], cfg["elites"])
        corridas.append({"semilla": semilla, "esfuerzo": e, "encontro_optimo": bool(e == e_opt),
                         "evaluacion_del_mejor": int(ev), "evaluaciones": int(total)})
    presupuesto = corridas[0]["evaluaciones"]
    exitos_ga = sum(c["encontro_optimo"] for c in corridas)

    #3. Azar con el mismo presupuesto, 30 veces
    azar = []
    for r in range(args.corridas):
        e = azar_chica(letras, ranuras, base, f, b, COSTO, CASTIGO, 4000 + r, presupuesto)
        azar.append({"semilla": 4000 + r, "esfuerzo": e, "encontro_optimo": bool(e == e_opt)})
    exitos_azar = sum(a["encontro_optimo"] for a in azar)
    prob_azar = 1 - (1 - empates / len(todas)) ** presupuesto

    resumen = {
        "letras": nombres, "posiciones": [int(p) for p in ranuras], "teclados_posibles": len(todas),
        "optimo": e_opt, "empates_en_optimo": empates, "pos_optimo": pos_opt,
        "letras_por_posicion_optimo": "".join(T.letras_en_posiciones(pos_opt)), "qwerty": e_qwerty,
        "genetico": {"configuracion": cfg, "presupuesto": presupuesto,
                     "pct_del_espacio": 100 * presupuesto / len(todas),
                     "encontro_optimo": exitos_ga, "corridas": args.corridas, "detalle": corridas},
        "azar": {"presupuesto": presupuesto, "encontro_optimo": exitos_azar, "corridas": args.corridas,
                 "probabilidad_teorica": prob_azar, "detalle": azar},
    }
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Genético ({cfg['poblacion']} x {cfg['generaciones']} generaciones = {presupuesto:,} evaluaciones, "
          f"{100 * presupuesto / len(todas):.1f}% del espacio): encontró el óptimo en {exitos_ga} de {args.corridas}")
    print(f"Azar con el mismo presupuesto: encontró el óptimo en {exitos_azar} de {args.corridas} "
          f"(se esperaba {100 * prob_azar:.1f}% de las veces)")


if __name__ == "__main__":
    main()
