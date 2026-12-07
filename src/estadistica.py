#Pruebas estadísticas: Mann-Whitney (genético contra azar, 30 contra 30)
#y Wilcoxon + prueba de signos contra QWERTY, Dvorak, Colemak y la meta. Usamos p < 0.05
#Se corre con: python src/estadistica.py --datos corpus

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parent.parent


#Lee los esfuerzos de las 30 corridas de una configuración
def esfuerzos_genetico(datos, nombre):
    carpeta = RAIZ / "resultados" / datos / "genetico" / nombre
    es = []
    for archivo in sorted(carpeta.glob("corrida_*.json")):
        es.append(json.loads(archivo.read_text(encoding="utf-8"))["esfuerzo"])
    return np.array(es)


#Lee los esfuerzos de las 30 repeticiones del azar
def esfuerzos_azar(datos):
    es = []
    with open(RAIZ / "resultados" / datos / "azar" / "azar.csv", encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            es.append(float(fila["esfuerzo"]))
    return np.array(es)


#Corre todas las pruebas estadísticas y guarda el JSON
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba")
    args = ap.parse_args()

    meta = json.loads((RAIZ / "resultados" / args.datos / "meta_exito.json").read_text(encoding="utf-8"))
    ga = esfuerzos_genetico(args.datos, "base")
    azar = esfuerzos_azar(args.datos)
    out = {"n_genetico": len(ga), "n_azar": len(azar), "alfa": 0.05}

    #1. Genético contra azar
    u, p = stats.mannwhitneyu(ga, azar, alternative="less")
    out["genetico_vs_azar"] = {"prueba": "Mann-Whitney U (un lado: genético < azar)", "U": float(u), "p": float(p),
                               "mediana_genetico": float(np.median(ga)), "mediana_azar": float(np.median(azar)),
                               "significativo": bool(p < 0.05)}
    print(f"Genético contra azar: mediana {np.median(ga):.4f} contra {np.median(azar):.4f}; "
          f"Mann-Whitney U = {u:.0f}, p = {p:.3g}")

    #2. Genético contra cada valor fijo
    out["genetico_vs_fijos"] = {}
    fijos = [("QWERTY", meta["qwerty"]), ("Dvorak", meta["dvorak_mejor"]), ("Colemak", meta["colemak"]),
             ("80% de QWERTY", 0.8 * meta["qwerty"])]
    for nombre, valor in fijos:
        w, p_w = stats.wilcoxon(ga - valor, alternative="less")
        debajo = int(np.sum(ga < valor))
        p_s = stats.binomtest(debajo, len(ga), 0.5, alternative="greater").pvalue
        out["genetico_vs_fijos"][nombre] = {
            "valor": valor, "corridas_por_debajo": debajo, "pct_vs_valor_mediana": 100 * (np.median(ga) / valor - 1),
            "wilcoxon_W": float(w), "wilcoxon_p": float(p_w), "signos_p": float(p_s),
            "significativo": bool(p_w < 0.05)}
        print(f"Genético contra {nombre} ({valor:.4f}): {debajo}/30 por debajo, mediana "
              f"{100 * (np.median(ga) / valor - 1):+.1f}%; Wilcoxon p = {p_w:.3g}, signos p = {p_s:.3g}")

    #3. Extra: configuraciones contra la base
    out["configuraciones_vs_base"] = {}
    carpeta = RAIZ / "resultados" / args.datos / "genetico"
    for sub in sorted(carpeta.iterdir()):
        if sub.is_dir() and sub.name != "base" and (sub / "resumen.json").exists():
            otra = esfuerzos_genetico(args.datos, sub.name)
            u, p = stats.mannwhitneyu(otra, ga, alternative="two-sided")
            out["configuraciones_vs_base"][sub.name] = {
                "mediana": float(np.median(otra)), "mediana_base": float(np.median(ga)), "U": float(u), "p": float(p),
                "significativo": bool(p < 0.05)}
            print(f"  {sub.name:<18} mediana {np.median(otra):.4f} contra base {np.median(ga):.4f}: "
                  f"Mann-Whitney p = {p:.3g}{'  (diferencia significativa)' if p < 0.05 else ''}")

    (RAIZ / "resultados" / args.datos / "estadistica.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
