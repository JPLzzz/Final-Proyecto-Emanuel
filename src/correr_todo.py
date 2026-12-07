#Corre TODO de principio a fin con un solo comando (si un paso falla, se para y te dice cuál)
#Con nuestro corpus: python src/correr_todo.py, con los 3 textos del profe: agrega --prueba
#Ojo: cierra juegos y programas pesados antes, porque cambian los tiempos de CPU contra GPU

import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent


#Corre cada paso en orden y se para si alguno falla
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    args = ap.parse_args()
    datos = "prueba" if args.prueba else "corpus"

    #La lista de pasos: (nombre, script y sus argumentos)
    pasos = [
        ("Pruebas del modelo", ["pruebas.py"]),
        ("Conteo de letras y pares", ["conteo.py"] + (["--prueba"] if args.prueba else [])),
        ("Estabilidad del corpus", ["estabilidad.py", "--datos", datos]),
        ("Líneas base fijas (QWERTY, Dvorak, Colemak)", ["lineas_base.py", "--datos", datos]),
        ("Pruebas del genético", ["pruebas_genetico.py"]),
        ("Azar (30 x 1,000,000)", ["azar.py", "--datos", datos]),
        ("Instancia chica (8 letras)", ["chica.py", "--datos", datos]),
        ("Genético: base, barrido y reinicio parcial", ["barrido.py", "--datos", datos]),
        ("GPU contra CPU", ["gpu.py", "--datos", datos]),
        ("Pruebas estadísticas", ["estadistica.py", "--datos", datos]),
        ("Remuestreo: ¿alcanza el corpus? (extra)", ["remuestreo.py", "--datos", datos]),
        ("Gráficas", ["graficas.py", "--datos", datos]),
        ("Resumen de todo en un CSV", ["resumen.py", "--datos", datos]),
    ]
    inicio = time.perf_counter()
    for nombre, comando in pasos:
        print(f"\n===== {nombre} =====", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, str(SRC / comando[0])] + comando[1:])
        if r.returncode != 0:
            sys.exit(f"\nFALLÓ el paso: {nombre}. Lo demás no se corrió.")
        print(f"({time.perf_counter() - t0:.0f} s)")
    print(f"\nTodo listo en {(time.perf_counter() - inicio) / 60:.1f} minutos. Resultados en resultados/{datos}/")


if __name__ == "__main__":
    main()
