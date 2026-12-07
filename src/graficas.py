#Todas las gráficas de la presentación (PNG), con el estilo de la propuesta
#Los colores los checamos con el validador de paletas (daltonismo y contraste)
#Se corre con: python src/graficas.py --datos corpus (guarda en resultados/<datos>/graficas/)

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent

#Colores de la presentación
FONDO = "#fafaf7"
TEXTO = "#1c2a1f"
TEXTO_2 = "#5a6a5e"
REJILLA = "#e4e7e2"
VERDE = "#2e7d4f"        #genético
VIOLETA = "#6a4ce2"      #azar
#Speedup (3 colores que pasan el validador aunque las líneas se crucen)
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
#Dedos, en orden meñique, anular, medio, índice (los vecinos se distinguen bien)
COLOR_DEDO = {"menique": "#257de0", "anular": "#f47230", "medio": "#00b894", "indice": "#f2a600"}
NOMBRE_DEDO = {"menique": "Meñique", "anular": "Anular", "medio": "Medio", "indice": "Índice"}

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 13, "axes.facecolor": FONDO, "figure.facecolor": FONDO,
    "savefig.facecolor": FONDO, "axes.edgecolor": REJILLA, "axes.labelcolor": TEXTO_2,
    "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "text.color": TEXTO, "axes.grid": True,
    "grid.color": REJILLA, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": TEXTO,
})


#Aclara un color mezclándolo con el fondo (para el relleno de las teclas)
def aclarar(color, cuanto):
    c = np.array(matplotlib.colors.to_rgb(color))
    f = np.array(matplotlib.colors.to_rgb(FONDO))
    return tuple(c * (1 - cuanto) + f * cuanto)


#Dibuja una línea de referencia con su nombre
#ha: texto a la derecha o izquierda de x_texto, va: arriba o abajo de la línea
def referencia(ax, y, texto, x_texto, ha="right", va="bottom"):
    ax.axhline(y, color=TEXTO_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(x_texto, y, f" {texto} ", color=TEXTO_2, fontsize=11, va=va, ha=ha)


#Arma los nombres de las partes de la meta y marca cuál es la más exigente
def nombres_meta(meta):
    partes = [("dvorak", meta["dvorak_mejor"], f"Meta: debajo de Dvorak ({meta['dvorak_mejor']:.3f})"),
              ("colemak", meta["colemak"], f"Meta: debajo de Colemak ({meta['colemak']:.3f})"),
              ("qwerty80", 0.8 * meta["qwerty"], f"Meta: 20% debajo de QWERTY ({0.8 * meta['qwerty']:.3f})")]
    mas_exigente = min(partes, key=lambda p: p[1])[0]
    nombres = {}
    for clave, valor, texto in partes:
        if clave == mas_exigente:
            texto += ", la parte más exigente"
        nombres[clave] = (valor, texto)
    return nombres


#Guarda una figura
def guardar(fig, carpeta, nombre):
    fig.savefig(carpeta / nombre, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  ", nombre)


#Lee los esfuerzos de las corridas de una configuración
def esfuerzos(datos, config):
    carpeta = RAIZ / "resultados" / datos / "genetico" / config
    return np.array([json.loads(p.read_text(encoding="utf-8"))["esfuerzo"]
                     for p in sorted(carpeta.glob("corrida_*.json"))])


#1. Convergencia: genético (mejor y promedio) contra azar, mismo presupuesto
def grafica_convergencia(datos, meta, carpeta):
    g = np.load(RAIZ / "resultados" / datos / "genetico" / "base" / "curvas.npz")
    a = np.load(RAIZ / "resultados" / datos / "azar" / "curvas.npz")
    x_ga = g["evaluaciones"][0] / 1000
    fig, ax = plt.subplots(figsize=(12, 6))
    q1, med, q3 = np.percentile(g["mejor"], [25, 50, 75], axis=0)
    ax.fill_between(x_ga, q1, q3, color=VERDE, alpha=0.18, lw=0)
    ax.plot(x_ga, med, color=VERDE, lw=2.2, label="Genético: mejor teclado (mediana de 30, banda = mitad central)")
    ax.plot(x_ga, np.median(g["promedio"], axis=0), color=VERDE, lw=1.5, ls=(0, (2, 2)),
            label="Genético: promedio de la población (mediana de 30)")
    x_az = a["evaluaciones"] / 1000
    ax.plot(x_az, np.median(a["curvas"], axis=0), color=VIOLETA, lw=2.2,
            label="Azar: mejor teclado encontrado (mediana de 30)")
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1 mil", "10 mil", "100 mil", "1 millón"])
    referencia(ax, meta["qwerty"], f"QWERTY ({meta['qwerty']:.3f})", 1000)
    referencia(ax, meta["colemak"], f"Colemak ({meta['colemak']:.3f})", 1000)
    referencia(ax, 0.8 * meta["qwerty"], f"Meta: 20% menos que QWERTY ({0.8 * meta['qwerty']:.3f})", 1000)
    #Dvorak va abajo de su línea para no encimarse con la línea del azar (que termina justo arriba)
    referencia(ax, meta["dvorak_mejor"], f"Dvorak ({meta['dvorak_mejor']:.3f})", 1000, va="top")
    #Marca dónde deja de mejorar (mediana de la última mejora)
    ultima = [int(np.nonzero(np.diff(c) < 0)[0].max()) + 1 for c in g["mejor"]]
    gen = int(np.median(ultima))
    ax.axvline(x_ga[gen], color=TEXTO_2, lw=1)
    ax.text(x_ga[gen] * 1.08, 2.45, f"el genético deja de mejorar\n(generación ~{gen})",
            fontsize=11, color=TEXTO_2, va="center")
    ax.set_xlabel("Evaluaciones gastadas (escala logarítmica; 1 generación ≈ 1,000 evaluaciones)")
    ax.set_ylabel("Esfuerzo (menos es mejor)")
    ax.set_title("Convergencia: genético contra azar con el mismo presupuesto")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=11)
    guardar(fig, carpeta, "convergencia.png")


#2. Cajas: 30 corridas del genético contra 30 del azar
def grafica_cajas(datos, meta, carpeta):
    ga = esfuerzos(datos, "base")
    azar = []
    with open(RAIZ / "resultados" / datos / "azar" / "azar.csv", encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            azar.append(float(fila["esfuerzo"]))
    azar = np.array(azar)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    rng = np.random.default_rng(0)
    for i, (valores, color, nombre) in enumerate([(ga, VERDE, "Genético"), (azar, VIOLETA, "Azar")]):
        ax.boxplot([valores], positions=[i], widths=0.45, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=aclarar(color, 0.75), edgecolor=color, lw=1.5),
                   medianprops=dict(color=color, lw=2.5), whiskerprops=dict(color=color, lw=1.5),
                   capprops=dict(color=color, lw=1.5))
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(valores)), valores, s=30, color=color,
                   edgecolor=FONDO, lw=1, zorder=3)
        ax.text(i + 0.3, np.median(valores), f"mediana {np.median(valores):.3f}", va="center", fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Genético\n30 corridas\n999,000 evaluaciones c/u",
                        "Azar\n30 repeticiones\n1,000,000 de teclados c/u"])
    ax.set_xlim(-0.5, 1.9)
    #Las partes de la meta que presentamos, con los nombres a la izquierda donde no hay puntos
    nm = nombres_meta(meta)
    referencia(ax, nm["dvorak"][0], nm["dvorak"][1], -0.5, ha="left")
    referencia(ax, nm["qwerty80"][0], nm["qwerty80"][1], -0.5, ha="left")
    referencia(ax, nm["colemak"][0], nm["colemak"][1], -0.5, ha="left")
    ax.set_ylabel("Esfuerzo (menos es mejor)")
    ax.set_title(f"Genético contra azar  (QWERTY = {meta['qwerty']:.3f}, fuera de la gráfica)")
    guardar(fig, carpeta, "cajas_genetico_vs_azar.png")


#3. Barrido: un parámetro a la vez, más el reinicio parcial
def grafica_barrido(datos, meta, carpeta):
    paneles = [
        ("Mutación", [("5%", "mutacion_05"), ("10%\n(base)", "base"), ("20%", "mutacion_20")]),
        ("Cruce", [("60%", "cruce_60"), ("80%\n(base)", "base"), ("100%", "cruce_100")]),
        ("Torneo", [("2", "torneo_2"), ("3\n(base)", "base"), ("5", "torneo_5")]),
        ("Mitigación", [("base", "base"), ("reinicio\nparcial", "reinicio_parcial")]),
    ]
    fig, ejes = plt.subplots(1, 4, figsize=(14, 6), sharey=True, gridspec_kw={"width_ratios": [3, 3, 3, 2]})
    rng = np.random.default_rng(1)
    mediana_base = np.median(esfuerzos(datos, "base"))
    for ax, (titulo, configs) in zip(ejes, paneles):
        for i, (etiqueta, nombre) in enumerate(configs):
            v = esfuerzos(datos, nombre)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=22, color=aclarar(VERDE, 0.35), lw=0, zorder=2)
            ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=TEXTO, lw=2.5, zorder=3)
        ax.axhline(mediana_base, color=TEXTO_2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([c[0] for c in configs])
        ax.set_xlim(-0.6, len(configs) - 0.4)
        ax.set_title(titulo, fontsize=14)
        ax.grid(axis="x", visible=False)
    ejes[0].set_ylabel("Esfuerzo del mejor teclado (menos es mejor)")
    ejes[-1].text(1.4, mediana_base, " mediana\n de la base", fontsize=10, color=TEXTO_2, va="center")
    fig.suptitle("Barrido de parámetros: 30 corridas por configuración (raya = mediana)", x=0.06, ha="left",
                 fontsize=15, fontweight="bold", color=TEXTO)
    guardar(fig, carpeta, "barrido.png")


#4. Speedup: CPU contra GPU
def grafica_speedup(datos, carpeta):
    filas = list(csv.DictReader(open(RAIZ / "resultados" / datos / "gpu" / "speedup.csv", encoding="utf-8")))
    n = np.array([int(f["teclados"]) for f in filas])
    series = [("CPU, 1 núcleo", "cpu_1_nucleo_ms", AZUL, "-"), ("CPU, 12 núcleos", "cpu_todos_ms", NARANJA, "-"),
              ("GPU, solo cálculo", "gpu_solo_kernel_ms", AQUA, "-"),
              ("GPU, con copias de datos", "gpu_con_copias_ms", AQUA, (0, (4, 3)))]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [11, 8]})

    #Panel izquierdo: tiempos
    for nombre, col, color, estilo in series:
        t = np.array([float(f[col]) for f in filas])
        ax.plot(n, t, color=color, lw=2.2, ls=estilo, marker="o", ms=7, label=nombre)
        ax.text(n[-1] * 1.25, t[-1], nombre, va="center", fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([f"{x:,}" for x in n])
    ax.set_xlim(70, n[-1] * 8)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Teclados calificados a la vez (tamaño de la población)")
    ax.set_ylabel("Tiempo (milisegundos, escala logarítmica)")
    ax.set_title("Tiempo para calificar teclados (RTX 4080 Super)")
    ax.legend(loc="upper left", fontsize=11)

    #Panel derecho: GPU contra los 12 núcleos, sin copias y CON copias
    #Arriba de 1 gana la GPU, abajo de 1 gana la CPU
    solo = np.array([float(f["speedup_kernel_vs_todos"]) for f in filas])
    copias = np.array([float(f["speedup_con_copias_vs_todos"]) for f in filas])
    x = np.arange(len(n))
    ancho = 0.38
    ax2.bar(x - ancho / 2 - 0.01, solo, ancho, color=AQUA, label="GPU, solo cálculo")
    ax2.bar(x + ancho / 2 + 0.01, copias, ancho, color=aclarar(AQUA, 0.6), edgecolor=AQUA, lw=1.5, hatch="//",
            label="GPU, con copias de datos")
    for i in range(len(n)):
        ax2.text(x[i] - ancho / 2 - 0.01, solo[i] + 0.05, f"{solo[i]:.2f}x", ha="center", fontsize=10)
        ax2.text(x[i] + ancho / 2 + 0.01, copias[i] + 0.05, f"{copias[i]:.2f}x", ha="center", fontsize=10)
    ax2.axhline(1, color=TEXTO, lw=1.5)
    ax2.text(len(n) - 0.5, 1.03, "empate", ha="right", va="bottom", fontsize=10, color=TEXTO_2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{v:,}" for v in n])
    ax2.set_xlabel("Teclados calificados a la vez")
    ax2.set_ylabel("Veces más rápida que la CPU de 12 núcleos")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=11)
    ax2.set_ylim(0, max(solo.max(), copias.max(), 1) * 1.25)
    if np.all(copias < 1):
        titulo = "Contando las copias, la CPU de 12 núcleos gana en todos los tamaños medidos"
    else:
        titulo = "GPU contra la CPU de 12 núcleos (arriba de 1 gana la GPU)"
    ax2.set_title(titulo, fontsize=13)
    guardar(fig, carpeta, "speedup.png")


#5. Teclado ganador junto a QWERTY
#Dibuja un teclado con el desfase real de las filas, coloreado por dedo
def dibujar_teclado(ax, pos, titulo):
    inv = T.letras_en_posiciones(pos)
    desfase = {1: 0.0, 2: 0.25, 3: 0.75}
    for p in range(27):
        fila = T.FILA[p]
        columna = p if fila == 1 else (p - 10 if fila == 2 else p - 20)
        x = columna + desfase[fila]
        y = 3 - fila
        color = COLOR_DEDO[T.DEDO[p]]
        ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=aclarar(color, 0.55), edgecolor=color, lw=1.5))
        ax.text(x + 0.5, y + 0.5, inv[p], ha="center", va="center", fontsize=22, fontweight="bold", color=TEXTO)
    #La línea que separa las manos (entre T|Y, G|H y B|N)
    xs = [5.0, 5.0, 5.25, 5.25, 5.75, 5.75]
    ys = [3.0, 2.0, 2.0, 1.0, 1.0, 0.0]
    ax.plot(xs, ys, color=TEXTO, lw=2.5, solid_capstyle="round")
    ax.text(2.5, -0.25, "mano izquierda", ha="center", fontsize=11, color=TEXTO_2)
    ax.text(8.0, -0.25, "mano derecha", ha="center", fontsize=11, color=TEXTO_2)
    ax.set_xlim(-0.1, 10.9)
    ax.set_ylim(-0.45, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(titulo, fontsize=15)


#Arma la figura del teclado ganador junto a QWERTY
def grafica_teclado(datos, meta, carpeta):
    corridas = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((RAIZ / "resultados" / datos / "genetico" / "base").glob("corrida_*.json"))]
    mejor = min(corridas, key=lambda c: c["esfuerzo"])
    fig, ejes = plt.subplots(2, 1, figsize=(11, 8.5))
    dibujar_teclado(ejes[0], T.QWERTY, f"QWERTY latino   (esfuerzo {meta['qwerty']:.3f})")
    pct = 100 * (mejor["esfuerzo"] / meta["qwerty"] - 1)
    dibujar_teclado(ejes[1], mejor["pos"], f"Mejor teclado del genético   (esfuerzo {mejor['esfuerzo']:.3f}, "
                                           f"{pct:+.0f}% contra QWERTY; corrida {mejor['corrida']})")
    #Nota de empates: el modelo no distingue anular de medio (2 x 2) ni las dos teclas
    #del índice en cada fila (2^6), así que hay 256 teclados con el mismo esfuerzo
    ejes[1].text(10.8, 0.5, "uno de 256 teclados\ncon el mismo esfuerzo", ha="right", va="center", fontsize=10,
                 color=TEXTO_2, style="italic")
    fig.legend(handles=[Patch(facecolor=aclarar(COLOR_DEDO[d], 0.55), edgecolor=COLOR_DEDO[d], label=NOMBRE_DEDO[d])
                        for d in ["menique", "anular", "medio", "indice"]],
               loc="lower center", ncol=4, fontsize=12, title="Dedo que toca cada tecla (las dos manos)",
               title_fontsize=12)
    guardar(fig, carpeta, "teclado_ganador_vs_qwerty.png")


#Los 7 mejores teclados distintos de las 30 corridas base, uno por imagen y todos juntos
#Si dos tienen el mismo esfuerzo, va primero la corrida con número más chico
def grafica_top7(datos, meta, carpeta):
    corridas = []
    for p in sorted((RAIZ / "resultados" / datos / "genetico" / "base").glob("corrida_*.json")):
        corridas.append(json.loads(p.read_text(encoding="utf-8")))
    corridas.sort(key=lambda c: (c["esfuerzo"], c["corrida"]))
    top = []
    vistos = []
    for c in corridas:
        if c["pos"] not in vistos:
            vistos.append(c["pos"])
            top.append(c)
        if len(top) == 7:
            break
    sub = carpeta / "top7"
    sub.mkdir(exist_ok=True)
    leyenda = []
    for d in ["menique", "anular", "medio", "indice"]:
        leyenda.append(Patch(facecolor=aclarar(COLOR_DEDO[d], 0.55), edgecolor=COLOR_DEDO[d], label=NOMBRE_DEDO[d]))
    #Una imagen por teclado
    titulos = []
    for i in range(len(top)):
        c = top[i]
        pct = 100 * (c["esfuerzo"] / meta["qwerty"] - 1)
        titulo = f"#{i + 1}   esfuerzo {c['esfuerzo']:.3f}   ({pct:+.0f}% contra QWERTY; corrida {c['corrida']})"
        if i > 0 and round(c["esfuerzo"], 6) == round(top[0]["esfuerzo"], 6):
            titulo += "   empata con el #1"
        titulos.append(titulo)
        fig, ax = plt.subplots(figsize=(11, 4.6))
        dibujar_teclado(ax, c["pos"], titulo)
        fig.legend(handles=leyenda, loc="lower center", ncol=4, fontsize=11, bbox_to_anchor=(0.5, -0.06))
        guardar(fig, sub, f"top{i + 1}.png")
    #Los 7 juntos, la leyenda va en el hueco número 8
    fig, ejes = plt.subplots(4, 2, figsize=(20, 15))
    for i in range(8):
        ax = ejes[i // 2][i % 2]
        if i < len(top):
            dibujar_teclado(ax, top[i]["pos"], titulos[i])
        else:
            ax.axis("off")
            ax.legend(handles=leyenda, loc="center", fontsize=14, title="Dedo que toca cada tecla",
                      title_fontsize=14)
    fig.suptitle("Los 7 mejores teclados del genético (30 corridas, configuración base)", fontsize=20,
                 fontweight="bold", x=0.02, ha="left", color=TEXTO)
    guardar(fig, carpeta, "top7_teclados.png")
    #Lista en texto
    print("\n  Top 7:")
    for i in range(len(top)):
        print(f"  #{i + 1}  {top[i]['esfuerzo']:.6f}  corrida {top[i]['corrida']}  semilla {top[i]['semilla']}")
        print("     " + T.dibujo_texto(top[i]["pos"]).replace("\n", "\n     "))


#6. Frecuencias de letras y pares
def grafica_frecuencias(datos, carpeta):
    z = np.load(RAIZ / "datos" / datos / "frecuencias.npz")
    f, b = z["f"], z["b"]
    fig, ejes = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [27, 21]})
    orden = np.argsort(-f)
    ejes[0].bar(range(27), 100 * f[orden], color=VERDE, width=0.75)
    ejes[0].set_xticks(range(27))
    ejes[0].set_xticklabels([T.LETRAS[i] for i in orden])
    for k in range(5):
        ejes[0].text(k, 100 * f[orden[k]] + 0.2, f"{100 * f[orden[k]]:.1f}", ha="center", fontsize=10)
    ejes[0].set_ylabel("% de todas las letras")
    ejes[0].set_title("Letras, de la más a la menos frecuente")
    top = np.argsort(-b.ravel())[:15]
    ejes[1].bar(range(15), 100 * b.ravel()[top], color=VERDE, width=0.75)
    ejes[1].set_xticks(range(15))
    ejes[1].set_xticklabels([(T.LETRAS[k // 27] + T.LETRAS[k % 27]).lower() for k in top], fontsize=12)
    ejes[1].set_ylabel("% de todos los pares")
    ejes[1].set_title("Los 15 pares seguidos más frecuentes")
    for ax in ejes:
        ax.grid(axis="x", visible=False)
    guardar(fig, carpeta, "frecuencias.png")


#7. Estabilidad del corpus
def grafica_estabilidad(datos, carpeta):
    archivo = RAIZ / "resultados" / datos / "estabilidad.npz"
    if not archivo.exists():
        print("   (no hay estabilidad.npz; corre src/estabilidad.py)")
        return
    z = np.load(archivo)
    #Colores de cada grupo (3 colores que pasan el validador)
    estilos = {"combinado": (AQUA, "Corpus combinado"), "academico": (AZUL, "Solo académico"),
               "informal": (NARANJA, "Solo informal")}
    fig, ejes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, clave, etiqueta in [(ejes[0], "cambio_letras_pp", "Cambio máximo en letras (puntos porcentuales)"),
                                (ejes[1], "cambio_pares_pct", "Distancia total en pares (%)")]:
        for grupo in z["grupos"]:
            color, nombre = estilos[str(grupo)]
            x = z[f"{grupo}_letras_acumuladas"] / 1000
            y = z[f"{grupo}_{clave}"]
            for r in range(len(y)):
                ax.plot(x[r], y[r], color=color, lw=0.6, alpha=0.18)
            xm = np.median(x, axis=0)
            ym = np.median(y, axis=0)
            ax.plot(xm, ym, color=color, lw=2.2, label=f"{nombre} ({len(xm)} textos, {xm[-1]:,.0f} mil letras)")
        ax.set_xscale("log")
        ax.set_xticks([10, 100, 1000])
        ax.set_xticklabels(["10 mil", "100 mil", "1 millón"])
        ax.set_xlabel("Letras acumuladas (escala logarítmica)")
        ax.set_ylabel(etiqueta)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", fontsize=11)
    ejes[0].set_title("Letras", fontsize=14)
    ejes[1].set_title("Pares seguidos", fontsize=14)
    fig.suptitle("Estabilidad: ¿cuánto cambian las frecuencias al agregar texto?", x=0.06, y=1.04, ha="left",
                 fontsize=16, fontweight="bold", color=TEXTO)
    fig.text(0.06, 0.975, "Cada grupo se compara contra su propio total; líneas claras = órdenes al azar, "
             "línea fuerte = mediana", ha="left", fontsize=12, color=TEXTO_2)
    guardar(fig, carpeta, "estabilidad.png")


#8. Remuestreo: ¿se cumple la meta con otros corpus parecidos?
def grafica_remuestreo(datos, carpeta):
    archivo = RAIZ / "resultados" / datos / "remuestreo.npz"
    if not archivo.exists():
        print("   (no hay remuestreo.npz; corre src/remuestreo.py)")
        return
    z = np.load(archivo)
    modos = [("ambas", "Se cambian\nlas dos mitades"), ("solo_informal", "Solo se cambian\nlos textos informales")]
    rng = np.random.default_rng(2)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    textos_cumple = []
    for fila, (modo, etiqueta) in enumerate(modos):
        meta = z[f"{modo}_meta"]
        mediano = z[f"{modo}_mediano"]
        n = len(meta)
        cumple = int(np.sum(mediano < meta))
        textos_cumple.append(cumple)
        ax.scatter(meta, fila + 0.17 + rng.uniform(-0.08, 0.08, n), s=16, color=TEXTO_2, alpha=0.6, lw=0,
                   label="Meta en ese corpus (la parte más exigente)" if fila == 0 else None)
        ax.scatter(mediano, fila - 0.17 + rng.uniform(-0.08, 0.08, n), s=16, color=VERDE, alpha=0.8, lw=0,
                   label="Teclado de la corrida mediana del genético" if fila == 0 else None)
        ax.text(meta.max() + 0.03, fila, f"cumple en {cumple} de {n}", va="center", fontsize=13,
                fontweight="bold", color=TEXTO)
    ax.set_yticks(range(len(modos)))
    ax.set_yticklabels([m[1] for m in modos])
    ax.set_ylim(-0.6, len(modos) - 0.4)
    x_min = min(z[f"{m}_mediano"].min() for m, _ in modos)
    x_max = max(z[f"{m}_meta"].max() for m, _ in modos)
    ax.set_xlim(x_min - 0.05, x_max + 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Esfuerzo (menos es mejor)")
    total = len(z[f"{modos[0][0]}_meta"])
    if min(textos_cumple) == total:
        titulo = f"El teclado cumple la meta en los {total} de {total} corpus remuestreados"
    else:
        titulo = f"El teclado cumple la meta en {min(textos_cumple)} a {max(textos_cumple)} de {total} corpus remuestreados"
    ax.set_title(titulo, pad=28)
    ax.text(0, 1.02, "Cada punto es un corpus armado sacando textos al azar (con reemplazo); "
            "el teclado es el mismo, solo cambian las frecuencias", transform=ax.transAxes, fontsize=11, color=TEXTO_2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=11)
    guardar(fig, carpeta, "remuestreo.png")


#Hace todas las gráficas, una por una
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba")
    args = ap.parse_args()
    meta = json.loads((RAIZ / "resultados" / args.datos / "meta_exito.json").read_text(encoding="utf-8"))
    carpeta = RAIZ / "resultados" / args.datos / "graficas"
    carpeta.mkdir(parents=True, exist_ok=True)
    print("Gráficas en", carpeta)
    grafica_frecuencias(args.datos, carpeta)
    grafica_estabilidad(args.datos, carpeta)
    grafica_remuestreo(args.datos, carpeta)
    grafica_convergencia(args.datos, meta, carpeta)
    grafica_cajas(args.datos, meta, carpeta)
    grafica_barrido(args.datos, meta, carpeta)
    grafica_speedup(args.datos, carpeta)
    grafica_teclado(args.datos, meta, carpeta)
    grafica_top7(args.datos, meta, carpeta)


if __name__ == "__main__":
    main()
