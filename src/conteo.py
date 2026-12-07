#Cuenta letras (27) y pares seguidos (27 x 27) del corpus, limpiando con las reglas de la sección 10.7
#Los TXT nunca se tocan: todo se limpia en memoria. Al final junta las mitades 0.5 y 0.5
#Se corre con: python src/conteo.py (agrega --prueba para los 3 textos del profe, guarda en datos/)

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teclado import LETRAS, N  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_PRUEBA = RAIZ / "CORPUS TECLADO" / "txt"
CARPETA_CORPUS = RAIZ / "Corpus(TEXTOS)"
MITADES = ["academico", "informal"]
PERIODOS = ["2000-2009", "2010-2019", "2020-2026", "fuera", "?"]

#El número de cada letra en minúscula: a es 0, ..., ñ es 14, ..., z es 26
ALFABETO = "abcdefghijklmnñopqrstuvwxyz"
NUMERO = {}
for i in range(N):
    NUMERO[ALFABETO[i]] = i

#Ligaduras que salen al convertir PDF (como ﬁ y ﬂ)
LIGADURAS = ["ﬀ", "ﬁ", "ﬂ", "ﬃ", "ﬄ", "ﬅ", "ﬆ"]

#Regla 3: palabra partida con guion al final del renglón
#Se brinca renglones vacíos y números de página entre las dos mitades ("prin-", "", "cesa")
RE_GUION = re.compile(
    r"([^\W\d_])[-­‐‑][ \t]*\r?\n"
    r"(?:[ \t]*\r?\n|[ \t]*\d{1,4}[ \t]*\r?\n)*"
    r"[ \t]*(?=[a-záéíóúüñ])"
)

#Títulos con letras separadas, como "P A N O R A M A   G E N E R A L"
RE_ESPACIADO = re.compile(r"^[ \t]*(?:[^\W\d_] {1,3}){4,}[^\W\d_][ \t]*$", re.MULTILINE)

#El título de una sección de referencias o bibliografía
RE_ENCABEZADO_REF = re.compile(
    r"^\s*(referencias(\s+bibliogr[aá]ficas)?|bibliograf[ií]a(\s+(citada|consultada|general))?"
    r"|obras\s+citadas|fuentes(\s+consultadas)?|literatura\s+citada)\s*[:.]?\s*$",
    re.IGNORECASE,
)

#Cosas típicas de una referencia
RE_ANIO = re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b")                                  #un año, como 1999 o 2015
RE_APELLIDO_COMA = re.compile(r"^\s*[A-ZÁÉÍÓÚÑ][\w'’\-]+(?:\s+[\w'’\-\.]+){0,3},\s")  #"Apellido, Nombre"
RE_NOTA = re.compile(r"^\s*\d{1,3}\s{2,}\S")                                        #nota al pie: "48  Jean..."
RE_PALABRA = re.compile(r"[^\W\d_]+")                                               #una palabra (solo letras)

#Palabras muy comunes en inglés y en español, para cachar renglones en inglés
EN = set("the and of to is are with for from this that which on by an as at its was were be or "
         "their these those has have been not but it".split())
ES = set("de la que el en y los las del se por un una con para es al lo como más mas o pero sus "
         "le ha su no este esta entre sobre también fue son".split())


#Junta un título con letras separadas: "P A N O R A M A" queda como "PANORAMA"
def juntar_espaciado(m):
    palabras = re.split(r" {2,}", m.group(0).strip())
    juntas = []
    for p in palabras:
        juntas.append(p.replace(" ", ""))
    return " ".join(juntas)


#¿Este párrafo parece referencia bibliográfica?
def parece_referencia(parrafo):
    t = parrafo.strip()
    if t == "":
        return True
    n = len(t.split())
    if n > 60:
        return False                       #muy largo: es texto normal
    if RE_ANIO.search(t):
        return True                        #trae un año
    if RE_APELLIDO_COMA.match(t):
        return True                        #empieza con "Apellido, "
    if t.startswith("___"):
        return True                        #"_____" = mismo autor que la anterior
    if "http" in t or "www." in t:
        return True                        #trae una página web
    if t.isdigit():
        return True                        #número de página
    if t[0].islower() and n <= 25:
        return True                        #pedacito que sigue de la referencia anterior
    return False


#¿Este párrafo es el título "Referencias" o "Bibliografía"?
def es_titulo_referencias(parrafo):
    renglones = parrafo.strip().split("\n")
    return bool(RE_ENCABEZADO_REF.match(renglones[0])) and len(renglones) <= 2


#Quita los bloques de referencias: arranca en el título y quita párrafos mientras parezcan referencia
#Se acaba con 2 párrafos seguidos que no lo parecen, o con 1 largo (25+ palabras). Esos se quedan
def quitar_referencias(texto, st):
    parrafos = re.split(r"\n[ \t]*\n", texto)
    salida = []
    dentro = False
    dudosos = []      #párrafos que no parecen referencia, por si el bloque ya se acabó
    for p in parrafos:
        if es_titulo_referencias(p):
            dentro = True
            dudosos = []
            st["parrafos_referencias"] += 1
            continue
        if not dentro:
            salida.append(p)
            continue
        if parece_referencia(p):
            st["parrafos_referencias"] += 1 + len(dudosos)
            dudosos = []
        else:
            dudosos.append(p)
            if len(dudosos) >= 2 or len(p.split()) >= 25:
                salida.extend(dudosos)
                dentro = False
                dudosos = []
    salida.extend(dudosos)
    return "\n\n".join(salida)


#Quita renglones que no son texto corrido:
#tablas, letras sueltas, encabezados repetidos, inglés y notas al pie con cita
def filtrar_renglones(texto, st):
    lineas = texto.split("\n")

    #Para comparar renglones sin importar mayúsculas ni espacios de más
    normales = []
    for l in lineas:
        normales.append(re.sub(r"\s+", " ", l.strip().lower()))
    repeticiones = Counter()
    for n in normales:
        if n != "":
            repeticiones[n] += 1

    salida = []
    for l, n in zip(lineas, normales):
        if n == "":
            salida.append(l)
            continue
        letras = 0
        digitos = 0
        for ch in n:
            if ch.isalpha():
                letras += 1
            if ch.isdigit():
                digitos += 1
        palabras = []
        for w in RE_PALABRA.findall(n):
            palabras.append(w.lower())
        en = 0
        es = 0
        for w in palabras:
            if w in EN:
                en += 1
            if w in ES:
                es += 1

        if digitos > 0 and digitos >= letras:
            st["renglones_tabla"] += 1           #más números que letras: tabla
        elif len(n.replace(" ", "")) == 1:
            st["renglones_tabla"] += 1           #una sola letra: texto vertical de tabla
        elif repeticiones[n] >= 5 and len(palabras) <= 8:
            st["renglones_repetidos"] += 1       #encabezados de página y de tabla
        elif en >= 2 and en > es:
            st["renglones_ingles"] += 1          #renglón en inglés
        elif RE_NOTA.match(l) and RE_ANIO.search(l):
            st["renglones_nota_cita"] += 1       #nota al pie que cita algo
        else:
            salida.append(l)
    return "\n".join(salida)


#Regla 4: minúsculas y sin acentos, pero la ñ se queda
#(la escondemos antes de quitar acentos y luego la regresamos)
def quitar_acentos_menos_ene(t):
    t = t.lower().replace("ñ", "\x00")
    t = unicodedata.normalize("NFD", t)
    sin_acentos = []
    for ch in t:
        if unicodedata.category(ch) != "Mn":     #"Mn" son las marcas de acento sueltas
            sin_acentos.append(ch)
    t = "".join(sin_acentos)
    return t.replace("\x00", "ñ")


#Limpia un texto crudo. Regresa el texto limpio y cuánta basura encontró
def limpiar(crudo, filtros=True):
    st = {"caracteres": 0, "digitos": 0, "eszett": 0, "ligaduras": 0, "guion_suave": 0,
          "palabras_crudas": 0, "guiones_unidos": 0, "titulos_espaciados": 0,
          "parrafos_referencias": 0, "renglones_tabla": 0, "renglones_repetidos": 0,
          "renglones_ingles": 0, "renglones_nota_cita": 0}

    #Para el reporte: cuánta basura trae el texto antes de limpiarlo
    for ch in crudo:
        if not ch.isspace():
            st["caracteres"] += 1
            if ch.isdigit():
                st["digitos"] += 1
    st["eszett"] = crudo.count("ß")
    for lig in LIGADURAS:
        st["ligaduras"] += crudo.count(lig)
    st["guion_suave"] = crudo.count("­")
    st["palabras_crudas"] = len(RE_PALABRA.findall(crudo))

    #Regla 1: NFC y luego NFKC (separa ligaduras: ﬁ queda como fi)
    #Antes, º y ª se vuelven espacio, porque NFKC los volvería las letras o y a ("7º" sería "7o")
    t = unicodedata.normalize("NFC", crudo)
    t = t.replace("º", " ").replace("ª", " ")
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("\r\n", "\n")

    #Regla 3: unir palabras partidas con guion (antes de quitar el guion suave)
    t, st["guiones_unidos"] = RE_GUION.subn(r"\1", t)

    #Regla 2: quitar el guion suave y la ß (se usó como separador de miles y espacio)
    t = t.replace("­", "")
    t = t.replace("ß", " ")

    #Regla 7 (opcional): títulos espaciados, referencias, tablas e inglés
    if filtros:
        t, st["titulos_espaciados"] = RE_ESPACIADO.subn(juntar_espaciado, t)
        t = quitar_referencias(t, st)
        t = filtrar_renglones(t, st)

    #Regla 4: minúsculas, sin acentos, la ñ protegida
    t = quitar_acentos_menos_ene(t)
    return t, st


#Cuenta (reglas 5, 6 y 8): solo valen las 27 letras, lo demás separa palabras,
#y los pares solo se cuentan dentro de cada palabra (el espacio corta)
def contar(texto):
    letras = np.zeros(N, dtype=np.int64)
    pares = np.zeros((N, N), dtype=np.int64)
    palabras = re.findall("[a-zñ]+", texto)
    for palabra in palabras:
        for letra in palabra:
            letras[NUMERO[letra]] += 1
        for i in range(len(palabra) - 1):
            pares[NUMERO[palabra[i]], NUMERO[palabra[i + 1]]] += 1
    return letras, pares, len(palabras)


#¿En qué periodo cae un año?
def periodo(anio):
    if anio is None:
        return "?"
    if 2000 <= anio <= 2009:
        return "2000-2009"
    if 2010 <= anio <= 2019:
        return "2010-2019"
    if 2020 <= anio <= 2026:
        return "2020-2026"
    return "fuera"


#Saca el año del nombre del archivo (MEX_2006_...)
def anio_de(nombre):
    m = re.match(r"MEX_(\d{4})_", nombre)
    if m:
        return int(m.group(1))
    return None


#La lista de textos a contar, como (mitad, archivo)
def listar(prueba):
    archivos = []
    if prueba:
        for ruta in sorted(CARPETA_PRUEBA.glob("*.txt")):
            archivos.append(("prueba", ruta))
        return archivos
    for mitad in MITADES:
        for ruta in sorted((CARPETA_CORPUS / mitad).glob("*.txt")):
            archivos.append((mitad, ruta))
    return archivos


#Pasa conteos a proporciones (que sumen 1)
def normalizar(v):
    total = v.sum()
    if total == 0:
        return v.astype(np.float64)
    return v / total


#Limpia y cuenta todos los textos, y guarda las tablas
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true", help="usar los 3 textos de CORPUS TECLADO/txt")
    ap.add_argument("--sin-filtros", action="store_true", help="no aplicar la regla 7")
    ap.add_argument("--etiqueta", default=None, help="subcarpeta de datos/ (por defecto: corpus o prueba)")
    args = ap.parse_args()

    #Dónde se guarda todo
    filtros = not args.sin_filtros
    etiqueta = args.etiqueta
    if etiqueta is None:
        etiqueta = "prueba" if args.prueba else "corpus"
        if not filtros:
            etiqueta += "_sin_filtros"
    destino = RAIZ / "datos" / etiqueta
    destino.mkdir(parents=True, exist_ok=True)

    archivos = listar(args.prueba)
    if len(archivos) == 0:
        sys.exit("No hay textos. Pon los .txt en Corpus(TEXTOS)/academico y /informal, o usa --prueba.")

    #Qué grupos hay (academico, informal o prueba), en ese orden
    grupos = []
    for g in MITADES + ["prueba"]:
        for mitad, _ in archivos:
            if mitad == g and g not in grupos:
                grupos.append(g)

    #Aquí se van sumando los conteos de cada grupo
    L = {}
    P = {}
    for g in grupos:
        L[g] = np.zeros(N, np.int64)
        P[g] = np.zeros((N, N), np.int64)

    filas = []
    letras_por_texto = []
    pares_por_texto = []
    cajones = Counter()

    #Limpia y cuenta cada texto, uno por uno
    for mitad, ruta in archivos:
        crudo = ruta.read_text(encoding="utf-8", errors="replace").lstrip("﻿")
        limpio, st = limpiar(crudo, filtros)
        le, pa, pal = contar(limpio)
        L[mitad] += le
        P[mitad] += pa
        letras_por_texto.append(le)
        pares_por_texto.append(pa)

        anio = anio_de(ruta.name)
        per = periodo(anio)
        cajones[(mitad, per, "textos")] += 1
        cajones[(mitad, per, "palabras")] += pal
        cajones[(mitad, per, "letras")] += int(le.sum())

        faltantes = ""
        for i in range(N):
            if le[i] == 0:
                faltantes += LETRAS[i]
        filas.append({
            "archivo": ruta.name, "mitad": mitad, "anio": anio, "periodo": per,
            "palabras_crudas": st["palabras_crudas"], "palabras_contadas": pal,
            "letras": int(le.sum()), "pares": int(pa.sum()),
            "pct_digitos": round(100 * st["digitos"] / max(st["caracteres"], 1), 2),
            "eszett": st["eszett"], "ligaduras": st["ligaduras"], "guion_suave": st["guion_suave"],
            "guiones_unidos": st["guiones_unidos"], "titulos_espaciados": st["titulos_espaciados"],
            "parrafos_referencias": st["parrafos_referencias"],
            "renglones_tabla": st["renglones_tabla"], "renglones_repetidos": st["renglones_repetidos"],
            "renglones_ingles": st["renglones_ingles"], "renglones_nota_cita": st["renglones_nota_cita"],
            "letras_faltantes": faltantes,
        })

    #Frecuencias (proporciones) de cada grupo, y luego se juntan con el mismo peso
    f_g = {}
    b_g = {}
    for g in grupos:
        f_g[g] = normalizar(L[g])
        b_g[g] = normalizar(P[g])
    f = np.mean([f_g[g] for g in grupos], axis=0)
    b = np.mean([b_g[g] for g in grupos], axis=0)

    aviso = None
    if not args.prueba and len(grupos) < 2:
        aviso = f"Solo hay textos en '{grupos[0]}': la frecuencia final usa solo esa mitad."

    guardar(destino, grupos, archivos, filas, cajones, L, P, f_g, b_g, f, b,
            letras_por_texto, pares_por_texto, filtros, aviso)
    resumen(grupos, filas, L, P, f, b, filtros, aviso, destino, len(archivos))


#Guarda todas las tablas en datos/<etiqueta>/
def guardar(destino, grupos, archivos, filas, cajones, L, P, f_g, b_g, f, b,
            letras_por_texto, pares_por_texto, filtros, aviso):
    #Frecuencias en formato de NumPy (para los demás scripts)
    extra = {}
    for g in grupos:
        extra["f_" + g] = f_g[g]
        extra["b_" + g] = b_g[g]
        extra["conteo_letras_" + g] = L[g]
        extra["conteo_pares_" + g] = P[g]
    np.savez(destino / "frecuencias.npz", f=f, b=b, grupos=np.array(grupos), **extra)

    #Conteos de cada texto (para la gráfica de estabilidad)
    np.savez(destino / "por_texto.npz",
             letras=np.array(letras_por_texto), pares=np.array(pares_por_texto),
             mitad=np.array([m for m, _ in archivos]), archivo=np.array([r.name for _, r in archivos]))

    #letras.csv, de la más frecuente a la menos
    with open(destino / "letras.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["letra"] + ["conteo_" + g for g in grupos] + ["frec_" + g for g in grupos] + ["frec_final"])
        for i in np.argsort(-f):
            renglon = [LETRAS[i]]
            for g in grupos:
                renglon.append(int(L[g][i]))
            for g in grupos:
                renglon.append(f"{f_g[g][i]:.6f}")
            renglon.append(f"{f[i]:.6f}")
            w.writerow(renglon)

    #pares.csv, del más frecuente al menos
    with open(destino / "pares.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["par"] + ["conteo_" + g for g in grupos] + ["frec_" + g for g in grupos] + ["frec_final"])
        for k in np.argsort(-b.ravel()):
            i = int(k) // N
            j = int(k) % N
            renglon = [LETRAS[i] + LETRAS[j]]
            for g in grupos:
                renglon.append(int(P[g][i, j]))
            for g in grupos:
                renglon.append(f"{b_g[g][i, j]:.6f}")
            renglon.append(f"{b[i, j]:.6f}")
            w.writerow(renglon)

    #reporte_textos.csv, un renglón por texto
    with open(destino / "reporte_textos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    #cajones.csv, palabras y letras por mitad y periodo
    with open(destino / "cajones.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["mitad", "periodo", "textos", "palabras", "letras"])
        for g in grupos:
            for per in PERIODOS:
                if cajones[(g, per, "textos")] > 0:
                    w.writerow([g, per, cajones[(g, per, "textos")], cajones[(g, per, "palabras")],
                                cajones[(g, per, "letras")]])

    #config.json, con qué opciones se corrió
    config = {
        "filtros_regla_7": filtros, "grupos": grupos, "textos": len(archivos),
        "combinacion": "promedio con el mismo peso de las frecuencias relativas de cada grupo",
        "aviso": aviso,
    }
    (destino / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


#Imprime un resumen en pantalla
def resumen(grupos, filas, L, P, f, b, filtros, aviso, destino, n_textos):
    total_letras = sum(L[g] for g in grupos)
    total_pares = sum(P[g] for g in grupos)
    print(f"Textos: {n_textos}  grupos: {grupos}  filtros regla 7: {filtros}")
    for r in filas:
        print(f"  {r['archivo']:<28} {r['mitad']:<10} palabras {r['palabras_contadas']:>8,}  letras {r['letras']:>9,}"
              f"  dig {r['pct_digitos']:>5}%  unidos {r['guiones_unidos']:>5}  ref {r['parrafos_referencias']:>5}"
              f"  tabla {r['renglones_tabla']:>6}  rep {r['renglones_repetidos']:>5}  ingl {r['renglones_ingles']:>4}"
              f"  nota {r['renglones_nota_cita']:>4}")
    print(f"Total: {int(total_letras.sum()):,} letras, {int(total_pares.sum()):,} pares")

    texto = []
    for i in np.argsort(-f):
        texto.append(f"{LETRAS[i].lower()} {100 * f[i]:.1f}")
    print("Letras (%):", ", ".join(texto))

    texto = []
    for k in np.argsort(-b.ravel())[:10]:
        i = int(k) // N
        j = int(k) % N
        texto.append(f"{LETRAS[i].lower()}{LETRAS[j].lower()} {100 * b[i, j]:.2f}")
    print("Pares (%):", ", ".join(texto))

    faltan = []
    for i in range(N):
        if total_letras[i] == 0:
            faltan.append(LETRAS[i])
    print("Letras que no aparecen:", faltan if faltan else "ninguna")
    if aviso:
        print("AVISO:", aviso)
    print(f"Guardado en {destino}")


if __name__ == "__main__":
    main()
