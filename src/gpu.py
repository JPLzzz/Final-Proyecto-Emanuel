#Versión en CUDA: la GPU califica muchos teclados a la vez, un hilo por teclado
#Revisa que dé lo mismo que la CPU y mide el speedup contra Numba (1 y 12 núcleos)
#Se corre con: python src/gpu.py --datos corpus (mejor con juegos y programas pesados cerrados)

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from numba import cuda
from numba.cuda import libdevice
from numba.core.errors import NumbaPerformanceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teclado as T  # noqa: E402
from rapido import CASTIGO, COSTO, esfuerzo_lote, esfuerzo_lote_1nucleo, teclados_al_azar  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
HILOS_POR_BLOQUE = 128
warnings.simplefilter("ignore", NumbaPerformanceWarning)


#Kernel: el hilo i califica el teclado i, con las mismas cuentas que la CPU
#Ojo: dmul_rn evita que la GPU junte multiplicar y sumar (FMA), que redondea distinto
#Así da exactamente lo mismo que la CPU
@cuda.jit
def kernel_esfuerzo(P, f, b, costo, castigo, salida):
    i = cuda.grid(1)
    if i < P.shape[0]:
        parte1 = 0.0
        for letra in range(27):
            parte1 += libdevice.dmul_rn(f[letra], costo[P[i, letra]])
        parte2 = 0.0
        for l1 in range(27):
            for l2 in range(27):
                parte2 += libdevice.dmul_rn(b[l1, l2], castigo[P[i, l1], P[i, l2]])
        salida[i] = parte1 + parte2


#Califica muchos teclados en la GPU (manda, calcula y regresa)
def esfuerzo_gpu(P, f, b):
    n = P.shape[0]
    d_P = cuda.to_device(P)
    d_f = cuda.to_device(f)
    d_b = cuda.to_device(b)
    d_costo = cuda.to_device(COSTO)
    d_castigo = cuda.to_device(CASTIGO)
    d_salida = cuda.device_array(n)
    bloques = (n + HILOS_POR_BLOQUE - 1) // HILOS_POR_BLOQUE
    kernel_esfuerzo[bloques, HILOS_POR_BLOQUE](d_P, d_f, d_b, d_costo, d_castigo, d_salida)
    return d_salida.copy_to_host()


#Mide cuánto tarda algo: lo repite varias veces y se queda con la mediana
def medir(funcion, repeticiones):
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - inicio)
    return float(np.median(tiempos))


#Compara la GPU contra la CPU y mide el speedup
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="prueba")
    args = ap.parse_args()
    z = np.load(RAIZ / "datos" / args.datos / "frecuencias.npz")
    f, b = z["f"], z["b"]
    salida = RAIZ / "resultados" / args.datos / "gpu"
    salida.mkdir(parents=True, exist_ok=True)
    nombre_gpu = cuda.get_current_device().name
    nombre_gpu = nombre_gpu.decode() if isinstance(nombre_gpu, bytes) else nombre_gpu
    print("GPU:", nombre_gpu)

    #1. ¿La GPU da lo mismo que la CPU?
    P = teclados_al_azar(100_000, semilla=99)
    cpu = esfuerzo_lote(P, f, b, COSTO, CASTIGO)
    gpu = esfuerzo_gpu(P, f, b)
    iguales = int(np.sum(cpu == gpu))
    dif_max = float(np.max(np.abs(cpu - gpu)))
    dif_rel = float(np.max(np.abs(cpu - gpu) / cpu))
    lentos = [T.esfuerzo(list(P[i]), f, b) for i in range(1000)]
    iguales_lenta = int(np.sum(np.array(lentos) == gpu[:1000]))
    print(f"GPU contra CPU (Numba): {iguales:,} de {len(P):,} idénticos; diferencia máxima {dif_max:.3g} "
          f"(relativa {dif_rel:.3g})")
    print(f"GPU contra esfuerzo() original: {iguales_lenta} de 1,000 idénticos")
    orden_cpu = np.argsort(cpu, kind="stable")
    orden_gpu = np.argsort(gpu, kind="stable")
    mismo_mejor = bool(orden_cpu[0] == orden_gpu[0])
    print(f"¿El mejor teclado es el mismo en CPU y GPU? {mismo_mejor}")

    #2. Medir el speedup
    filas = []
    d_f = cuda.to_device(f)
    d_b = cuda.to_device(b)
    d_costo = cuda.to_device(COSTO)
    d_castigo = cuda.to_device(CASTIGO)
    for n in [100, 1_000, 10_000, 100_000]:
        P = teclados_al_azar(n, semilla=n)
        reps = max(5, 200_000 // n)
        d_P = cuda.to_device(P)
        d_sal = cuda.device_array(n)
        bloques = (n + HILOS_POR_BLOQUE - 1) // HILOS_POR_BLOQUE

        #Solo el kernel (los datos ya están en la GPU)
        def solo_kernel():
            kernel_esfuerzo[bloques, HILOS_POR_BLOQUE](d_P, d_f, d_b, d_costo, d_castigo, d_sal)
            cuda.synchronize()

        #Todo completo: mandar teclados, calcular y traer resultados
        def con_copias():
            dp = cuda.to_device(P)
            kernel_esfuerzo[bloques, HILOS_POR_BLOQUE](dp, d_f, d_b, d_costo, d_castigo, d_sal)
            d_sal.copy_to_host()

        solo_kernel()   #para que compile antes de medir
        esfuerzo_lote_1nucleo(P[:2], f, b, COSTO, CASTIGO)
        esfuerzo_lote(P[:2], f, b, COSTO, CASTIGO)
        t_1 = medir(lambda: esfuerzo_lote_1nucleo(P, f, b, COSTO, CASTIGO), reps)
        t_n = medir(lambda: esfuerzo_lote(P, f, b, COSTO, CASTIGO), reps)
        t_k = medir(solo_kernel, reps)
        t_c = medir(con_copias, reps)
        fila = {"teclados": n, "cpu_1_nucleo_ms": 1000 * t_1, "cpu_todos_ms": 1000 * t_n,
                "gpu_solo_kernel_ms": 1000 * t_k, "gpu_con_copias_ms": 1000 * t_c,
                "speedup_kernel_vs_1_nucleo": t_1 / t_k, "speedup_kernel_vs_todos": t_n / t_k,
                "speedup_con_copias_vs_todos": t_n / t_c}
        filas.append(fila)
        print(f"  {n:>7,} teclados: CPU 1 núcleo {1000 * t_1:8.3f} ms | CPU todos {1000 * t_n:7.3f} ms | "
              f"GPU kernel {1000 * t_k:7.3f} ms | GPU con copias {1000 * t_c:7.3f} ms | "
              f"speedup kernel vs 1 núcleo {t_1 / t_k:6.1f}x, vs todos {t_n / t_k:5.1f}x")

    with open(salida / "speedup.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        for fila in filas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in fila.items()})
    (salida / "comparacion.json").write_text(json.dumps({
        "gpu": nombre_gpu, "teclados_comparados": len(cpu), "identicos_cpu_gpu": iguales,
        "diferencia_maxima": dif_max, "diferencia_relativa_maxima": dif_rel,
        "identicos_vs_funcion_original_de_1000": iguales_lenta, "mismo_mejor_teclado": mismo_mejor,
        "hilos_por_bloque": HILOS_POR_BLOQUE, "precision": "float64",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
