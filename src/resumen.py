#Junta TODOS los resultados en un solo CSV, leyendo lo que dejaron los demás scripts
#Se corre con: python src/resumen.py --datos corpus (UTF-8 con BOM para que Excel lea la ñ)

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402
from conteo import CARPETA_CORPUS, limpiar  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


#Lee un JSON de resultados
def leer(datos, *partes):
    return json.loads((RAIZ / "resultados" / datos / Path(*partes)).read_text(encoding="utf-8"))


#Lee los JSON de todas las corridas de una configuración
def corridas(datos, config):
    carpeta = RAIZ / "resultados" / datos / "genetico" / config
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob("corrida_*.json"))]


#Mide cómo usa un teclado las filas, las manos y los dedos
def uso_teclado(pos, f, b):
    fila = {1: 0.0, 2: 0.0, 3: 0.0}
    menique = 0.0
    for l in range(27):
        fila[T.FILA[pos[l]]] += f[l]
        if T.DEDO[pos[l]] == "menique":
            menique += f[l]
    alternadas = misma_mano = mismo_dedo = 0.0
    for i in range(27):
        for j in range(27):
            p, q = pos[i], pos[j]
            if T.MANO[p] != T.MANO[q]:
                alternadas += b[i, j]
            elif T.DEDO[p] != T.DEDO[q]:
                misma_mano += b[i, j]
            else:
                mismo_dedo += b[i, j]
    return {"fila central": fila[2], "fila de arriba": fila[1], "fila de abajo": fila[3], "meñique": menique,
            "pares con manos alternadas": alternadas, "pares misma mano dedos distintos": misma_mano,
            "pares con el mismo dedo": mismo_dedo}


#Junta todos los resultados en el CSV
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="corpus")
    args = ap.parse_args()
    d = args.datos
    filas = []

    #Agrega un renglón al CSV
    def agregar(seccion, concepto, valor, unidad="", nota="", fuente=""):
        if isinstance(valor, float):
            if valor != 0 and abs(valor) < 0.001:
                valor = f"{valor:.3g}"          #números muy chicos (valores p) en notación científica
            else:
                valor = round(valor, 6)
        filas.append([seccion, concepto, valor, unidad, nota, fuente])

    z = np.load(RAIZ / "datos" / d / "frecuencias.npz")
    f, b = z["f"], z["b"]
    meta = leer(d, "meta_exito.json")

    #--- Corpus y conteo ---
    S = "0. Corpus y conteo"
    reporte = list(csv.DictReader(open(RAIZ / "datos" / d / "reporte_textos.csv", encoding="utf-8")))
    for mitad in ["academico", "informal"]:
        r = [x for x in reporte if x["mitad"] == mitad]
        if r:
            agregar(S, f"Textos {mitad}", len(r), "textos", fuente="datos/reporte_textos.csv")
            agregar(S, f"Palabras {mitad}", sum(int(x["palabras_contadas"]) for x in r), "palabras")
            agregar(S, f"Letras {mitad}", sum(int(x["letras"]) for x in r), "letras")
    agregar(S, "Letras totales", sum(int(x["letras"]) for x in reporte), "letras")
    agregar(S, "Pares totales", sum(int(x["pares"]) for x in reporte), "pares")
    agregar(S, "Combinación de mitades", "0.5 académico + 0.5 informal", "",
            "cada mitad pesa 50% aunque tenga distinto número de letras")
    for i in np.argsort(-f)[:10]:
        agregar(S, f"Frecuencia letra {T.LETRAS[i]}", 100 * f[i], "%", fuente="datos/letras.csv")
    for k in np.argsort(-b.ravel())[:10]:
        agregar(S, f"Frecuencia par {T.LETRAS[k // 27]}{T.LETRAS[k % 27]}", 100 * b.ravel()[k], "%",
                fuente="datos/pares.csv")
    agregar(S, "Pares de la misma letra (ll, rr, ee...)", 100 * float(np.trace(b)), "% de los pares",
            "castigo 3 por la regla presentada; cuestan igual en cualquier teclado")

    #--- Líneas base ---
    S = "1. Líneas base"
    agregar(S, "QWERTY latino", meta["qwerty"], "esfuerzo", fuente="resultados/meta_exito.json")
    agregar(S, "Dvorak (mejor de 24 formas)", meta["dvorak_mejor"], "esfuerzo",
            f"huecos 0,1,2,20 = {meta['dvorak_variante']}; {100 * (meta['dvorak_mejor'] / meta['qwerty'] - 1):+.1f}% vs QWERTY")
    agregar(S, "Colemak", meta["colemak"], "esfuerzo", f"{100 * (meta['colemak'] / meta['qwerty'] - 1):+.1f}% vs QWERTY")
    agregar(S, "80% de QWERTY", meta["umbral_20pct_qwerty"], "esfuerzo")
    agregar(S, "Meta de éxito (el más exigente de los tres)", meta["umbral_final"], "esfuerzo",
            "criterio presentado: debajo de Dvorak y Colemak y 20% menos que QWERTY")
    agregar(S, "QWERTY peor que Dvorak y Colemak", "sí" if meta["validacion_modelo_qwerty_peor_que_ambos"] else "no",
            "", "indicio de que la función mide razonablemente")
    az = leer(d, "azar", "resumen.json")
    for k, n in [("mediana", "mediana"), ("minimo", "mínimo"), ("maximo", "máximo"), ("q1", "Q1"), ("q3", "Q3")]:
        agregar(S, f"Azar 30 x 1,000,000: {n}", az[k], "esfuerzo", fuente="resultados/azar/resumen.json")
    agregar(S, "Azar: tiempo total", az["segundos_total"], "segundos")

    #--- Genético base ---
    S = "2. Genético base"
    g = leer(d, "genetico", "base", "resumen.json")
    c = g["configuracion"]
    agregar(S, "Configuración", f"población {c['poblacion']}, {c['generaciones']} generaciones, cruce {c['cruce']}, "
            f"mutación {c['mutacion']}, torneo {c['torneo']}, élites {c['elites']}", "",
            fuente="resultados/genetico/base/resumen.json")
    agregar(S, "Evaluaciones por corrida", g["evaluaciones_por_corrida"], "evaluaciones")
    agregar(S, "Corridas", g["corridas"], "corridas", f"semillas {g['semillas'][0]} a {g['semillas'][-1]}")
    for k, n in [("mediana", "Mediana"), ("minimo", "Mínimo"), ("maximo", "Máximo"), ("q1", "Q1"), ("q3", "Q3")]:
        agregar(S, n, g[k], "esfuerzo")
    for nombre, valor in [("QWERTY", meta["qwerty"]), ("Dvorak", meta["dvorak_mejor"]), ("Colemak", meta["colemak"])]:
        agregar(S, f"Mediana contra {nombre}", 100 * (g["mediana"] / valor - 1), "%")
    agregar(S, "Tasa de éxito", 100 * g["tasa_exito"], "% de corridas")
    agregar(S, "¿La mediana cumple el criterio?", "sí" if g["mediana_cumple_criterio"] else "no")
    agregar(S, "Tiempo total (30 corridas)", g["segundos_total"], "segundos")
    curvas = np.load(RAIZ / "resultados" / d / "genetico" / "base" / "curvas.npz")["mejor"]
    ultima = [int(np.nonzero(np.diff(cv) < 0)[0].max()) + 1 for cv in curvas]
    agregar(S, "Última generación que mejoró (mediana)", int(np.median(ultima)), "generación",
            f"máximo {max(ultima)}; después ya no mejora (riesgo de diversidad, lámina 13)")

    #--- Barrido y reinicio ---
    S = "3. Barrido y reinicio parcial"
    est = leer(d, "estadistica.json")
    for fila in csv.DictReader(open(RAIZ / "resultados" / d / "genetico" / "barrido.csv", encoding="utf-8")):
        p = est["configuraciones_vs_base"].get(fila["config"], {}).get("p", "")
        nota = f"Mann-Whitney contra base p = {p:.3g}" if p != "" else "configuración base"
        agregar(S, f"{fila['config']}: mediana", float(fila["mediana"]), "esfuerzo", nota,
                "resultados/genetico/barrido.csv")
        agregar(S, f"{fila['config']}: tasa de éxito", 100 * float(fila["tasa_exito"]), "%")
    base_por_semilla = {x["semilla"]: x["esfuerzo"] for x in corridas(d, "base")}
    rein = corridas(d, "reinicio_parcial")
    if rein:
        nr = [x["reinicios"] for x in rein]
        agregar(S, "Reinicio: reinicios por corrida", f"{min(nr)} a {max(nr)}", "reinicios",
                "si pasan 50 generaciones sin mejorar se reemplaza el 50% peor (élites conservadas)")
        agregar(S, "Reinicio: corridas que mejoraron vs base (misma semilla)",
                sum(x["esfuerzo"] < base_por_semilla[x["semilla"]] for x in rein), "de 30")
        agregar(S, "Reinicio: corridas que empeoraron vs base (misma semilla)",
                sum(x["esfuerzo"] > base_por_semilla[x["semilla"]] for x in rein), "de 30")

    #--- Instancia chica ---
    S = "4. Instancia chica (8 letras)"
    ch = leer(d, "chica", "resumen.json")
    agregar(S, "Letras", " ".join(ch["letras"]), "", "las 8 más frecuentes, en sus 8 posiciones de QWERTY",
            "resultados/chica/resumen.json")
    agregar(S, "Teclados posibles (fuerza bruta)", ch["teclados_posibles"], "teclados")
    agregar(S, "Óptimo de la fuerza bruta", ch["optimo"], "esfuerzo", f"{ch['empates_en_optimo']} teclado(s) con ese valor")
    agregar(S, "Presupuesto del genético chico", ch["genetico"]["presupuesto"], "evaluaciones",
            f"{ch['genetico']['pct_del_espacio']:.1f}% del espacio")
    agregar(S, "Genético encontró el óptimo", ch["genetico"]["encontro_optimo"], f"de {ch['genetico']['corridas']}")
    agregar(S, "Azar (mismo presupuesto) encontró el óptimo", ch["azar"]["encontro_optimo"], f"de {ch['azar']['corridas']}",
            f"se esperaba {100 * ch['azar']['probabilidad_teorica']:.1f}%")

    #--- GPU ---
    S = "5. GPU (CUDA)"
    gp = leer(d, "gpu", "comparacion.json")
    agregar(S, "GPU", gp["gpu"], "", fuente="resultados/gpu/comparacion.json")
    agregar(S, "Teclados idénticos GPU vs CPU", f"{gp['identicos_cpu_gpu']:,} de {gp['teclados_comparados']:,}", "",
            "con dmul_rn (sin FMA) para que redondee igual que la CPU")
    agregar(S, "Diferencia máxima GPU vs CPU", gp["diferencia_maxima"], "esfuerzo")
    for fila in csv.DictReader(open(RAIZ / "resultados" / d / "gpu" / "speedup.csv", encoding="utf-8")):
        n = int(fila["teclados"])
        agregar(S, f"{n:,} teclados: CPU 1 núcleo", float(fila["cpu_1_nucleo_ms"]), "ms", fuente="resultados/gpu/speedup.csv")
        agregar(S, f"{n:,} teclados: CPU 12 núcleos", float(fila["cpu_todos_ms"]), "ms")
        agregar(S, f"{n:,} teclados: GPU solo cálculo", float(fila["gpu_solo_kernel_ms"]), "ms")
        agregar(S, f"{n:,} teclados: GPU con copias", float(fila["gpu_con_copias_ms"]), "ms")
        agregar(S, f"{n:,} teclados: speedup GPU vs 1 núcleo", float(fila["speedup_kernel_vs_1_nucleo"]), "veces")
        agregar(S, f"{n:,} teclados: speedup GPU vs 12 núcleos", float(fila["speedup_kernel_vs_todos"]), "veces",
                "solo cálculo; menos de 1 = la CPU gana")
        agregar(S, f"{n:,} teclados: speedup GPU con copias vs 12 núcleos", float(fila["speedup_con_copias_vs_todos"]),
                "veces", "contando mandar y traer datos; menos de 1 = la CPU gana")
    filas_gpu = list(csv.DictReader(open(RAIZ / "resultados" / d / "gpu" / "speedup.csv", encoding="utf-8")))
    con_copias = [float(x["speedup_con_copias_vs_todos"]) for x in filas_gpu]
    tamanos = ", ".join(f"{int(x['teclados']):,}" for x in filas_gpu)
    if all(v < 1 for v in con_copias):
        agregar(S, "Contando las copias, ¿quién gana?", "la CPU de 12 núcleos, en todos los tamaños medidos", "",
                f"tamaños medidos: {tamanos}; GPU con copias entre {min(con_copias):.2f}x y {max(con_copias):.2f}x")
    else:
        ganan = [x["teclados"] for x in filas_gpu if float(x["speedup_con_copias_vs_todos"]) >= 1]
        agregar(S, "Contando las copias, ¿quién gana?", f"la GPU gana desde {int(ganan[0]):,} teclados", "",
                f"tamaños medidos: {tamanos}")

    #--- Estadística ---
    S = "6. Pruebas estadísticas"
    x = est["genetico_vs_azar"]
    agregar(S, "Genético vs azar: Mann-Whitney U", x["U"], "", "un lado: genético < azar", "resultados/estadistica.json")
    agregar(S, "Genético vs azar: p", x["p"], "", "significativo" if x["significativo"] else "no significativo")
    for nombre, v in est["genetico_vs_fijos"].items():
        agregar(S, f"Genético vs {nombre}: corridas por debajo", v["corridas_por_debajo"], "de 30")
        agregar(S, f"Genético vs {nombre}: Wilcoxon p", v["wilcoxon_p"], "")
        agregar(S, f"Genético vs {nombre}: prueba de signos p", v["signos_p"], "")

    #--- Estabilidad y remuestreo ---
    S = "7. Estabilidad y remuestreo"
    e = np.load(RAIZ / "resultados" / d / "estabilidad.npz")
    for grupo in e["grupos"]:
        acum = e[f"{grupo}_letras_acumuladas"]
        cl = e[f"{grupo}_cambio_letras_pp"]
        cp = e[f"{grupo}_cambio_pares_pct"]
        n = acum.shape[1]
        agregar(S, f"{grupo}: textos y letras", f"{n} textos, {int(acum[0, -1]):,} letras", "", fuente="resultados/estabilidad.npz")
        agregar(S, f"{grupo}: cambio en letras sin el último texto", float(np.median(cl[:, -2])), "puntos porcentuales",
                "cuánto mueve las frecuencias de letras agregar el último texto (mediana de 20 órdenes)")
        agregar(S, f"{grupo}: cambio en pares sin el último texto", float(np.median(cp[:, -2])), "%")
        mitad = n // 2 - 1
        agregar(S, f"{grupo}: cambio en pares con la mitad de los textos", float(np.median(cp[:, mitad])), "%")
    agregar(S, "Ojo con la gráfica", "cada grupo se compara contra su propio total", "",
            "por eso siempre termina en 0; el remuestreo es la prueba más fuerte")
    rm = leer(d, "remuestreo.json")
    for modo, r in rm.items():
        agregar(S, f"Remuestreo {modo}: QWERTY peor que Dvorak y Colemak", r["pct_orden_qwerty_peor"], "% de 200",
                fuente="resultados/remuestreo.json")
        agregar(S, f"Remuestreo {modo}: Dvorak mejor que Colemak", r["pct_dvorak_mejor_que_colemak"], "% de 200")
        agregar(S, f"Remuestreo {modo}: teclado de la corrida mediana cumple la meta", r["pct_mediano_cumple"], "% de 200")
        agregar(S, f"Remuestreo {modo}: teclado ganador cumple la meta", r["pct_ganador_cumple"], "% de 200")
        agregar(S, f"Remuestreo {modo}: peor margen del teclado mediano vs meta",
                r["margen_mediano_vs_meta_pct"]["peor"], "%", "negativo = por debajo de la meta (bien)")
        agregar(S, f"Remuestreo {modo}: rango 95% de la meta", f"{r['meta']['p2.5']:.4f} a {r['meta']['p97.5']:.4f}",
                "esfuerzo")
    agregar(S, "Conclusión", "alcanza para las conclusiones", "",
            "letras estables; pares informales todavía se mueven un poco; más informal = trabajo futuro")

    #--- Revisión de textos ---
    S = "8. Revisión de textos"
    for clave, nombre in [("eszett", "ß"), ("ligaduras", "ligaduras"), ("guion_suave", "guiones invisibles"),
                          ("renglones_ingles", "renglones en inglés"), ("parrafos_referencias", "párrafos de referencias"),
                          ("renglones_tabla", "renglones de tabla"), ("renglones_repetidos", "renglones repetidos")]:
        total = sum(int(x[clave]) for x in reporte)
        peor = max(reporte, key=lambda x: int(x[clave]))
        agregar(S, f"Total de {nombre}", total, "", f"máximo en un texto: {peor[clave]} ({peor['archivo']})" if total else "",
                "datos/reporte_textos.csv")
    z2 = np.load(RAIZ / "datos" / d / "por_texto.npz")
    L, M = z2["letras"], z2["mitad"]
    promedio = {m: L[M == m].sum(0) / L[M == m].sum() for m in set(M)}
    dist = []
    for i in range(len(L)):
        dif = L[i] / L[i].sum() - promedio[M[i]]
        dist.append((100 * np.abs(dif).max(), str(z2["archivo"][i]), T.LETRAS[int(np.argmax(np.abs(dif)))]))
    peor = max(dist)
    agregar(S, "Texto más distinto a su mitad", peor[1], "", f"letra {peor[2]} difiere {peor[0]:.2f} puntos; normal en textos cortos")
    #Repetidos entre archivos y uso de "que" (solo si es nuestro corpus)
    if d == "corpus":
        textos = {}
        for m in ["academico", "informal"]:
            for p in sorted((CARPETA_CORPUS / m).glob("*.txt")):
                textos[p.name] = (m, re.findall("[a-zñ]+", limpiar(p.read_text(encoding="utf-8"), True)[0]))
        dueno = {}
        compartidas = 0
        for nombre, (m, w) in textos.items():
            for i in range(0, len(w) - 12, 6):
                frase = " ".join(w[i:i + 12])
                if frase in dueno and dueno[frase] != nombre:
                    compartidas += 1
                dueno.setdefault(frase, nombre)
        agregar(S, "Frases de 12 palabras repetidas entre archivos", compartidas, "", "0 = no hay textos duplicados")
        for m in ["academico", "informal"]:
            w = [x for mm, ws in textos.values() if mm == m for x in ws]
            cnt = Counter(w)
            agregar(S, f"'que' en {m}", 100 * cnt["que"] / len(w), "% de las palabras",
                    "explica por qué la Q sale alta" if m == "informal" else "")
            agregar(S, f"'q' o 'k' sueltas en {m}", cnt["q"] + cnt["k"], "palabras")

    #--- Teclado ganador ---
    S = "9. Teclado ganador vs QWERTY"
    cs = sorted(corridas(d, "base"), key=lambda x: x["esfuerzo"])
    ganador = cs[0]
    agregar(S, "Teclado ganador (fila de arriba)", " ".join(T.letras_en_posiciones(ganador["pos"])[0:10]), "",
            f"corrida {ganador['corrida']}, semilla {ganador['semilla']}", "resultados/genetico/base/")
    agregar(S, "Teclado ganador (fila central)", " ".join(T.letras_en_posiciones(ganador["pos"])[10:20]))
    agregar(S, "Teclado ganador (fila de abajo)", " ".join(T.letras_en_posiciones(ganador["pos"])[20:27]))
    agregar(S, "Esfuerzo del ganador", ganador["esfuerzo"], "esfuerzo",
            f"{100 * (ganador['esfuerzo'] / meta['qwerty'] - 1):+.1f}% vs QWERTY")
    uq = uso_teclado(T.QWERTY, f, b)
    ug = uso_teclado(ganador["pos"], f, b)
    for k in uq:
        agregar(S, f"{k}: QWERTY", 100 * uq[k], "%")
        agregar(S, f"{k}: ganador", 100 * ug[k], "%")
    centrales = Counter("".join(sorted("".join(T.letras_en_posiciones(x["pos"])[10:20]))) for x in cs)
    comun, veces = centrales.most_common(1)[0]
    agregar(S, "Fila central más repetida en las 30 corridas", " ".join(comun), "", f"en {veces} de 30 corridas")
    agregar(S, "Idea del ganador", "vocales en la mano derecha, consonantes comunes en la izquierda", "",
            "el español alterna consonante y vocal, así que las manos se turnan")

    salida = RAIZ / "resultados" / d / "resumen_resultados.csv"
    with open(salida, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["seccion", "concepto", "valor", "unidad", "nota", "fuente"])
        w.writerows(filas)
    print(f"{len(filas)} renglones en {salida}")


if __name__ == "__main__":
    main()
