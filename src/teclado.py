#Todo el modelo del teclado: posiciones, dedos, costos, castigos, esfuerzo y los 135 bits
#Los números salen de lo que presentamos (láminas 4, 6 y 9) y NO se cambian aquí
#Un teclado es una lista pos de 27 números: pos[letra] = tecla donde va (0 es Q, 10 es A, 26 es M)

from itertools import permutations

#Las 27 letras en orden alfabético español (la Ñ va después de la N)
LETRAS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
          "Ñ", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
N = 27

#El número de cada letra: A es 0, B es 1, ..., Ñ es 14, ..., Z es 26
IDX = {}
for i in range(N):
    IDX[LETRAS[i]] = i

#La tabla de la sección 3, una fila por tecla: (tecla de QWERTY, fila, mano, dedo)
#Fila: 1 arriba, 2 centro, 3 abajo. Mano: "I" izquierda, "D" derecha
POSICIONES = [
    ("Q", 1, "I", "menique"), ("W", 1, "I", "anular"), ("E", 1, "I", "medio"),
    ("R", 1, "I", "indice"), ("T", 1, "I", "indice"), ("Y", 1, "D", "indice"),
    ("U", 1, "D", "indice"), ("I", 1, "D", "medio"), ("O", 1, "D", "anular"),
    ("P", 1, "D", "menique"),
    ("A", 2, "I", "menique"), ("S", 2, "I", "anular"), ("D", 2, "I", "medio"),
    ("F", 2, "I", "indice"), ("G", 2, "I", "indice"), ("H", 2, "D", "indice"),
    ("J", 2, "D", "indice"), ("K", 2, "D", "medio"), ("L", 2, "D", "anular"),
    ("Ñ", 2, "D", "menique"),
    ("Z", 3, "I", "menique"), ("X", 3, "I", "anular"), ("C", 3, "I", "medio"),
    ("V", 3, "I", "indice"), ("B", 3, "I", "indice"), ("N", 3, "D", "indice"),
    ("M", 3, "D", "indice"),
]

#Separa cada columna de la tabla en su propia lista
TECLA = []
FILA = []
MANO = []
DEDO = []
for tecla, fila, mano, dedo in POSICIONES:
    TECLA.append(tecla)
    FILA.append(fila)
    MANO.append(mano)
    DEDO.append(dedo)


#Parte 1 del esfuerzo, qué tan incómoda es cada tecla:
#centro 1, arriba 2, abajo 3, y +1 si la toca el meñique
def tabla_costo():
    costo = []
    for p in range(N):
        if FILA[p] == 2:
            c = 1
        elif FILA[p] == 1:
            c = 2
        else:
            c = 3
        if DEDO[p] == "menique":
            c = c + 1
        costo.append(c)
    return costo


#Parte 2, castigo por tocar la tecla p y luego la q: manos distintas 0,
#misma mano 1, mismo dedo 3 + 1 por fila que salta (R y T son el mismo índice)
#La misma tecla dos veces ("ll") cuenta como mismo dedo: vale 3
def tabla_castigo():
    castigo = []
    for p in range(N):
        renglon = []
        for q in range(N):
            if MANO[p] != MANO[q]:
                c = 0
            elif DEDO[p] != DEDO[q]:
                c = 1
            else:
                c = 3 + abs(FILA[p] - FILA[q])
            renglon.append(c)
        castigo.append(renglon)
    return castigo


COSTO = tabla_costo()
CASTIGO = tabla_castigo()


#Las dos partes del esfuerzo por separado: cada letra x costo de su tecla,
#más cada par x su castigo. Son 27 + 729 multiplicaciones y sumas
def esfuerzo_partes(pos, f, b):
    parte1 = 0.0
    for letra in range(N):
        parte1 += f[letra] * COSTO[pos[letra]]
    parte2 = 0.0
    for l1 in range(N):
        for l2 in range(N):
            parte2 += b[l1][l2] * CASTIGO[pos[l1]][pos[l2]]
    return parte1, parte2


#Esfuerzo total de un teclado (lo que queremos bajar)
def esfuerzo(pos, f, b):
    parte1, parte2 = esfuerzo_partes(pos, f, b)
    return float(parte1 + parte2)


#Aptitud para el genético: 1/(1+E). Con torneo da igual, pero es lo que presentamos
def aptitud(e):
    return 1.0 / (1.0 + e)


#Teclados de referencia

#Arma un teclado a partir de la letra que va en cada tecla (None = hueco)
def desde_filas(filas):
    pos = [-1] * N
    for p in range(len(filas)):
        letra = filas[p]
        if letra is not None:
            pos[IDX[letra]] = p
    return pos


#QWERTY latino: cada letra en su propia tecla
QWERTY = desde_filas(TECLA)

#Colemak (EE. UU.) pasado a nuestras 27 teclas, fila por fila
#La Ñ va al único hueco: la tecla 9, donde Colemak tiene el punto y coma
COLEMAK = desde_filas(list("QWFPGJLUY") + ["Ñ"] + list("ARSTDHNEIO") + list("ZXCVBKM"))

#Dvorak (EE. UU.) pasado a nuestras 27 teclas, fila por fila
#Las teclas 0, 1, 2 y 20 tienen signos en Dvorak, ahí van W, V, Z y Ñ (probamos las 4! = 24 formas)
DVORAK_FILAS = [None, None, None] + list("PYFGCRL") + list("AOEUIDHTNS") + [None] + list("QJKXBM")
DVORAK_HUECOS = [0, 1, 2, 20]
DVORAK_SOBRAN = ["W", "V", "Z", "Ñ"]


#Las 24 formas de poner W, V, Z y Ñ en los huecos de Dvorak
def dvorak_variantes():
    variantes = []
    for orden in permutations(DVORAK_SOBRAN):
        filas = list(DVORAK_FILAS)
        for i in range(4):
            filas[DVORAK_HUECOS[i]] = orden[i]
        nombre = "".join(orden)
        variantes.append((nombre, desde_filas(filas)))
    return variantes


#Se queda con la forma de Dvorak de menor esfuerzo (su mejor caso)
#Regresa la mejor (nombre, teclado, esfuerzo) y la lista de las 24
def mejor_dvorak(f, b):
    todas = []
    for nombre, pos in dvorak_variantes():
        todas.append((nombre, pos, esfuerzo(pos, f, b)))
    mejor = todas[0]
    for v in todas:
        if v[2] < mejor[2]:
            mejor = v
    return mejor, todas


#¿Es válido? 27 letras, cada una en una tecla distinta de 0 a 26
def es_valido(pos):
    return len(pos) == N and sorted(pos) == list(range(N))


#Al revés de pos: qué letra hay en cada tecla
def letras_en_posiciones(pos):
    inv = [None] * N
    for letra in range(N):
        inv[pos[letra]] = LETRAS[letra]
    return inv


#Dibuja el teclado en texto, con el desfase de las 3 filas
def dibujo_texto(pos):
    inv = letras_en_posiciones(pos)
    arriba = " ".join(inv[0:10])
    centro = "  " + " ".join(inv[10:20])
    abajo = "   " + " ".join(inv[20:27])
    return arriba + "\n" + centro + "\n" + abajo


#Los 135 bits: 27 genes de 5 bits, el bit más grande primero
BITS = 5


#Teclado (27 posiciones) a 135 bits. Ejemplo: la tecla 10 queda como 01010
def codificar(pos):
    bits = []
    for p in pos:
        texto = format(int(p), "05b")
        for c in texto:
            bits.append(int(c))
    return bits


#135 bits de vuelta a 27 posiciones. Pueden salir 27 a 31 (inválidos), eso lo arregla la reparación
def decodificar(bits):
    pos = []
    for i in range(N):
        bloque = bits[BITS * i: BITS * i + BITS]
        texto = "".join(str(int(x)) for x in bloque)
        pos.append(int(texto, 2))
    return pos


#Muestra los bits en bloques de 5
def bits_texto(bits):
    texto = "".join(str(int(x)) for x in bits)
    bloques = []
    for i in range(0, len(texto), BITS):
        bloques.append(texto[i:i + BITS])
    return " ".join(bloques)
