#Líneas base fijas con nuestra función: QWERTY latino, Dvorak (la mejor de sus 24 formas) y Colemak
#También calcula la meta de éxito. El azar va aparte, en azar.py
#Se corre con: python src/lineas_base.py --datos corpus

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


#Lee las frecuencias que dejó conteo.py
def cargar(datos):
    z = np.load(RAIZ / "datos" / datos / "frecuencias.npz")
    return z["f"], z["b"]


#Califica QWERTY, Dvorak y Colemak, y calcula la meta
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba", help="subcarpeta de datos/ con frecuencias.npz")
    args = ap.parse_args()
    f, b = cargar(args.datos)
    salida = RAIZ / "resultados" / args.datos
    salida.mkdir(parents=True, exist_ok=True)

    #Le damos a Dvorak su mejor caso (de las 24 formas de llenar sus huecos)
    mejor, variantes = T.mejor_dvorak(f, b)
    nombre_dvorak, pos_dvorak, e_dvorak = mejor

    teclados = [
        ("QWERTY", T.QWERTY),
        (f"Dvorak (mejor de 24: huecos 0,1,2,20 = {nombre_dvorak})", pos_dvorak),
        ("Colemak", T.COLEMAK),
    ]
    e_qwerty = T.esfuerzo(T.QWERTY, f, b)

    #Califica cada teclado, lo imprime y lo guarda en el CSV
    with open(salida / "lineas_base_fijas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["teclado", "esfuerzo", "parte_letras", "parte_pares", "pct_vs_qwerty", "letras_por_posicion"])
        for nombre, pos in teclados:
            e = T.esfuerzo(pos, f, b)
            parte1, parte2 = T.esfuerzo_partes(pos, f, b)
            pct = 100 * (e / e_qwerty - 1)
            w.writerow([nombre, f"{e:.6f}", f"{parte1:.6f}", f"{parte2:.6f}", f"{pct:+.2f}",
                        "".join(T.letras_en_posiciones(pos))])
            print(f"{nombre:<45} E = {e:.4f}  (letras {parte1:.4f} + pares {parte2:.4f})  {pct:+6.2f}% vs QWERTY")
            print("   " + T.dibujo_texto(pos).replace("\n", "\n   "))

    esfuerzos = sorted(v[2] for v in variantes)
    print(f"Dvorak, 24 formas: mejor {esfuerzos[0]:.4f}, peor {esfuerzos[-1]:.4f}")

    #La meta de éxito tal como la presentamos:
    #debajo de Dvorak y de Colemak, y al menos 20% menos que QWERTY
    e_colemak = T.esfuerzo(T.COLEMAK, f, b)
    meta = {
        "criterio": "mediana de 30 corridas por debajo de Dvorak y de Colemak, y al menos 20% menos que QWERTY",
        "qwerty": e_qwerty, "dvorak_mejor": e_dvorak, "dvorak_variante": nombre_dvorak, "colemak": e_colemak,
        "umbral_20pct_qwerty": 0.8 * e_qwerty,
        "umbral_final": min(e_dvorak, e_colemak, 0.8 * e_qwerty),
        "validacion_modelo_qwerty_peor_que_ambos": bool(e_qwerty > e_dvorak and e_qwerty > e_colemak),
    }
    (salida / "meta_exito.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMeta: E < {meta['umbral_final']:.4f}  (Dvorak {e_dvorak:.4f}, Colemak {e_colemak:.4f}, "
          f"80% QWERTY {0.8 * e_qwerty:.4f})")
    print("QWERTY sale peor que Dvorak y Colemak:", meta["validacion_modelo_qwerty_peor_que_ambos"])


if __name__ == "__main__":
    main()
