"""Generación de bigráficas aleatorias para las pruebas.

Las flaciones T_sr (inflaciones y deflaciones) son cambios de variable enteros,
así que preservan el tipo Dynkin. Partiendo de D_n (o A_n, E_n) y aplicando
flaciones al azar, más una permutación de vértices, se obtienen bigráficas del
mismo tipo con estructuras muy variadas."""
from __future__ import annotations
import random
import numpy as np


def cartan_dynkin(tipo: str, n: int):
    A = 2 * np.eye(n, dtype=int)
    if tipo == "A":
        aristas = [(i, i + 1) for i in range(n - 1)]
    elif tipo == "D":  # vértices 0 y 1 unidos a 2; cadena 2-3-...-(n-1)
        aristas = [(0, 2), (1, 2)] + [(i, i + 1) for i in range(2, n - 1)]
    elif tipo == "E":  # rama corta en el vértice 2 (numeración de la figura 2.2)
        aristas = [(0, 3), (1, 2), (2, 3)] + [(i, i + 1) for i in range(3, n - 1)]
    else:
        raise ValueError(tipo)
    for u, v in aristas:
        A[u, v] = A[v, u] = -1
    return A


def flacion(A, s, r):
    """T_sr con d = -a_rs: inflación si a_rs = +1, deflación si a_rs = -1.

    Equivale a E^T A E con E = I + d e_s e_r^T, pero en O(n): a la columna r
    se le suma d veces la columna s y luego lo mismo con los renglones."""
    d = -int(A[r, s])
    B = A.copy()
    B[:, r] += d * B[:, s]
    B[r, :] += d * B[s, :]
    return B


def aleatoria(tipo: str, n: int, pasos: int = 60, rng=random):
    A = cartan_dynkin(tipo, n)
    for _ in range(pasos):
        s = rng.randrange(n)
        vecinos = np.flatnonzero(A[s])
        vecinos = vecinos[vecinos != s]
        if len(vecinos) == 0:
            continue
        r = int(rng.choice(list(vecinos)))
        B = flacion(A, s, r)
        fila_r = np.delete(B[r], r)
        if B[r, r] == 2 and np.abs(fila_r).max() <= 1:  # sigue siendo bigráfica simple
            A = B
    p = list(range(n))
    rng.shuffle(p)
    return A[np.ix_(p, p)]


def perturbar(A, rng=random):
    """Cambia una entrada fuera de la diagonal: produce casos negativos o de otro tipo."""
    A = A.copy()
    n = len(A)
    i, j = rng.sample(range(n), 2)
    opciones = [x for x in (-1, 0, 1) if x != A[i, j]]
    A[i, j] = A[j, i] = rng.choice(opciones)
    return A


def espejo_denso(n: int):
    """Bigráfica densa de tipo D_n (n par, n >= 6) con orden de n^2 aristas.

    Es un núcleo espejo B = (K1 + K2) - ab: K1 y K2 son gráficas completas
    con n/2 + 1 vértices que comparten a y b; todas las aristas son punteadas
    salvo las de K2 que inciden en a, que son sólidas, de modo que las dos
    copias de ab tienen estilos opuestos. Tiene m = n(n+2)/4 - 2 aristas.
    """
    import itertools
    from .bigrafica import Bigrafica
    if n % 2 or n < 6:
        raise ValueError("n debe ser par y al menos 6")
    p = (n - 2) // 2
    X = [f"x{i}" for i in range(p)]
    Y = [f"y{i}" for i in range(p)]
    solidas, punteadas = [], []
    for S, voltear in ((X, False), (Y, True)):
        for u, v in itertools.combinations(["a", "b"] + S, 2):
            if {u, v} == {"a", "b"}:
                continue
            if voltear and "a" in (u, v):
                solidas.append((u, v))
            else:
                punteadas.append((u, v))
    return Bigrafica(["a", "b"] + X + Y, solidas, punteadas)
