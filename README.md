# El mejor teclado para el español

Proyecto de ICC390 Cómputo Evolutivo.

**Integrantes:** Gustavo Abraham Flores Galindo y Josecarlo Porchas López

## De qué trata

Buscamos en qué tecla conviene poner cada una de las 27 letras del español (de la A a la Z, más la Ñ) para que escribir cueste el menor esfuerzo posible. El resto del teclado (números, signos, espacio) no cambia.

Hay 27! teclados posibles, más o menos 1.09 x 10^28. Probarlos todos es imposible, y el problema es una asignación cuadrática (QAP), que no tiene un método exacto práctico para este tamaño. Por eso usamos un algoritmo genético.

## Cómo calificamos un teclado

El esfuerzo tiene dos partes, y menos es mejor:

1. **Cada letra:** qué tanto se usa por qué tan incómoda es su tecla.
   - Fila del centro 1, fila de arriba 2, fila de abajo 3.
   - Se suma 1 si la toca el meñique.
2. **Cada par de letras seguidas** (dentro de una palabra): qué tanto se usa por un castigo.
   - Manos distintas 0.
   - Misma mano con dedos distintos 1.
   - Mismo dedo 3, más 1 por cada fila que salta.

Ejemplo con una sola palabra en QWERTY: HOLA da 11 (letras 6 + pares 5) y SOL da 8.

Qué dedo toca cada tecla sigue la mecanografía al tacto estándar: los dedos descansan en A S D F y J K L Ñ, y cada índice cubre dos columnas.

## El corpus

Las frecuencias de letras y de pares salen de 48 textos escritos en México entre 2000 y 2026, como muestra del español latinoamericano.

| Periodo | Académicos | Informales (blogs) |
|---|---|---|
| 2000 a 2009 | 8 | 8 |
| 2010 a 2019 | 8 | 8 |
| 2020 a 2026 | 8 | 8 |

- En total son 1,001,804 letras.
- Lo académico tiene unas 3 veces más palabras que lo informal, así que las frecuencias de cada mitad se calculan por separado y se juntan con el mismo peso: 50% y 50%.
- Al contar, el texto se limpia: se quitan acentos (la ñ se queda), bibliografías, tablas y renglones en inglés, y se unen palabras partidas con guion. Los archivos originales no se modifican.
- Las letras más usadas son E (13.4%), A (12.1%) y O (9.2%). Los pares más usados son DE, EN y ES.

## El algoritmo genético

- **Representación:** 135 bits, 27 genes de 5 bits. Cada gen dice en qué tecla (0 a 26) va una letra.
- **Población inicial:** 1,000 teclados válidos al azar.
- **Selección:** torneo de 3.
- **Cruce (80%):** de un punto, cortando solo entre genes. Después se repara el hijo: si dos letras quedaron en la misma tecla, las teclas libres se reparten al azar.
- **Mutación (10%):** se intercambian dos letras.
- **Élites:** los 2 mejores pasan sin cambios a la siguiente generación.
- **Reemplazo:** generacional, durante 1,000 generaciones.
- **Presupuesto:** 999,000 evaluaciones por corrida. Se hacen 30 corridas con semillas distintas.

## Contra quién se compara

- **QWERTY latino, Dvorak y Colemak**, calificados con la misma fórmula. A Dvorak le faltan 4 letras (W, V, Z, Ñ); se probaron las 24 formas de acomodarlas y se usó la mejor.
- **Azar:** 1,000,000 de teclados al azar, quedándose con el mejor, repetido 30 veces. Es el mismo presupuesto que el genético.

**Criterio de éxito (fijado antes de correr):** la mediana de las 30 corridas debe quedar por debajo de Dvorak, por debajo de Colemak y al menos 20% abajo de QWERTY.

## Resultados

| Teclado | Esfuerzo |
|---|---|
| QWERTY latino | 2.811 |
| Colemak | 2.125 |
| Azar (mediana de 30) | 1.979 |
| Dvorak (mejor de sus 24 formas) | 1.948 |
| **Genético (mediana de 30 corridas)** | **1.635** |

- **Se cumple el criterio:** el genético queda 42% abajo de QWERTY, 16% abajo de Dvorak y 23% abajo de Colemak. Las 30 de 30 corridas lo cumplen.
- **No fue suerte:** contra el azar, la prueba de Mann-Whitney da p = 1.5 x 10^-11.
- **Instancia chica:** con solo 8 letras (40,320 teclados) se probaron todos para conocer el mejor. El genético lo encontró en 23 de 30 corridas, y el azar con el mismo presupuesto en 4 de 30.
- **Barrido de parámetros:** se probaron mutación 5, 10 y 20%, cruce 60, 80 y 100% y torneo de 2, 3 y 5, cambiando uno a la vez. Todos dan casi lo mismo y ninguna diferencia es significativa.
- **Convergencia:** la mitad de las corridas deja de mejorar cerca de la generación 77. Se probó un reinicio parcial (cambiar la mitad peor de la población), pero no mejoró ninguna corrida.
- **¿Alcanza el corpus?** Se armaron 200 corpus nuevos sacando textos al azar de los nuestros, y en los 200 el teclado sigue cumpliendo la meta.
- **CPU contra GPU:** la versión en CUDA da exactamente los mismos resultados. Solo calculando es hasta 3 veces más rápida que la CPU de 12 núcleos, pero contando el tiempo de mandar y traer datos, la CPU gana en todos los tamaños medidos, porque calificar un teclado es muy poco trabajo.

### El teclado ganador

```
F L P D M X Q Y H Ñ
 T R N C S A O I E U
  Z J B V G K W
```

Esfuerzo 1.619. Las vocales quedaron en la mano derecha y las consonantes más comunes en la izquierda. Como en español casi siempre se alternan consonante y vocal, las manos se van turnando:

- Lo que se teclea en la fila del centro sube de 33% (QWERTY) a 76%.
- Los pares con el mismo dedo bajan de 10.3% a 1.5%.

## Limitaciones

- Los costos y castigos los fijamos nosotros con lógica; no están medidos.
- El modelo no distingue el dedo anular del medio ni las dos columnas del índice, así que hay 256 teclados con el mismo esfuerzo.
- El corpus es un piloto (1 millón de letras), y lo informal es más chico y solo de blogs.
- No se consideran acentos, mayúsculas, secuencias de 3 letras ni la costumbre de cada persona.
- Nadie ha probado este teclado escribiendo de verdad.

## Cómo correrlo

Desde la carpeta del proyecto:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/correr_todo.py
```

- Tarda unos 3 minutos y deja todo en `resultados/corpus/`.
- Con `--prueba` usa los 3 textos de ejemplo de `CORPUS TECLADO/txt/` en lugar del corpus.
- La parte de GPU (`gpu.py`) necesita una tarjeta NVIDIA.
- Todas las semillas están fijas, así que se obtienen los mismos números cada vez (salvo los tiempos).

Cada paso también se puede correr solo, por ejemplo:

```
.venv\Scripts\python.exe src/pruebas.py
.venv\Scripts\python.exe src/lineas_base.py --datos corpus
.venv\Scripts\python.exe src/graficas.py --datos corpus
```

## Carpetas

- `src/`: el código.
- `Corpus(TEXTOS)/`: los textos del corpus, separados en `academico/` e `informal/`.
- `datos/corpus/`: las frecuencias de letras y pares que salen de los textos.
- `resultados/corpus/`: las corridas, tablas y gráficas.
  - `resumen_resultados.csv`: todos los números en una sola tabla.
  - `genetico/`: cada corrida guardada con su semilla, su teclado y su esfuerzo.
  - `graficas/`: las imágenes de la presentación.
- `referencia/`: la presentación de la propuesta y la imagen de los dedos.
- `CORPUS TECLADO/`: material que nos compartió el profesor.

## Archivos de `src/`

| Archivo | Qué hace |
|---|---|
| `teclado.py` | El modelo: teclas, dedos, costos, castigos y la fórmula del esfuerzo |
| `conteo.py` | Limpia los textos y cuenta letras y pares |
| `rapido.py` | La misma fórmula compilada con Numba para que sea rápida |
| `lineas_base.py` | Califica QWERTY, Dvorak y Colemak y calcula la meta |
| `azar.py` | El rival al azar (1,000,000 de teclados, 30 veces) |
| `genetico.py` | El algoritmo genético |
| `barrido.py` | Prueba distintos parámetros y el reinicio parcial |
| `chica.py` | La instancia de 8 letras con fuerza bruta |
| `gpu.py` | La versión en CUDA y la comparación de tiempos |
| `estadistica.py` | Las pruebas estadísticas |
| `estabilidad.py` y `remuestreo.py` | Revisan si el corpus alcanza |
| `graficas.py` y `resumen.py` | Hacen las gráficas y la tabla de resultados |
| `pruebas.py` y `pruebas_genetico.py` | Revisan que el modelo y el genético funcionen bien |
| `correr_todo.py` | Corre todo en orden |
