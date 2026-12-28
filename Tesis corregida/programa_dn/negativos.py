"""Casos negativos difíciles: bigráficas que NO son de tipo D_n pero se le parecen.

Categorías:
  A        positivas de tipo A_n (4 <= n <= 30), obtenidas por flaciones;
  E        positivas de tipo E_6, E_7, E_8;
  D+1      bigráficas de tipo D_n con una sola entrada cambiada (cambio de estilo,
           arista quitada o arista agregada) que dejan de ser de tipo D;
  densa+1  lo mismo a partir de la familia densa espejo_denso;
  det4     no definidas positivas pero con determinante 4, el de D_n: una prueba
           que solo mirara el determinante las aceptaría.
Para cada caso se comprueba que el criterio algebraico dice "no es D" y que el clasificador
también; además se cuenta en qué paso lo rechaza el clasificador. Los rechazos
en la última etapa ("el bloque especial no es un pegado de D-núcleo") son los
que dependen del árbol SPQR y de la regla de estilos.
"""
import random, sys, time
from collections import Counter
import networkx as nx
import numpy as np
from dn import Bigrafica, clasificar_D
from dn.generador import aleatoria, espejo_denso
from dn.criterio_algebraico import tipo_dynkin_algebraico


def det_entero(A):
    """Determinante exacto (Bareiss con intercambio de renglones)."""
    M = [list(map(int, f)) for f in np.asarray(A)]
    n, signo, prev = len(M), 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            p = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if p is None:
                return 0
            M[k], M[p] = M[p], M[k]; signo = -signo
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return signo * M[-1][-1]


def conexa(A):
    n = len(A)
    return nx.is_connected(nx.from_numpy_array((A != 0).astype(int) - np.eye(n, dtype=int)))


def un_cambio(A, rng):
    """Cambia una entrada fuera de la diagonal a otro valor de {-1, 0, 1}."""
    A = A.copy(); n = len(A)
    i, j = rng.sample(range(n), 2)
    A[i, j] = A[j, i] = rng.choice([v for v in (-1, 0, 1) if v != A[i, j]])
    return A


def generar(cat, rng):
    while True:
        if cat == "A":
            return aleatoria("A", rng.randint(4, 30), pasos=rng.randint(5, 150), rng=rng)
        if cat == "E":
            return aleatoria("E", rng.choice((6, 7, 8)), pasos=rng.randint(5, 150), rng=rng)
        if cat == "D+1":
            A = un_cambio(aleatoria("D", rng.randint(4, 30), pasos=rng.randint(5, 150), rng=rng), rng)
        elif cat == "densa+1":
            bg = espejo_denso(2 * rng.randint(3, 15))
            p = list(range(len(bg))); rng.shuffle(p)
            A = un_cambio(bg.matriz()[np.ix_(p, p)], rng)
        elif cat == "det4":
            A = aleatoria("D", rng.randint(4, 20), pasos=rng.randint(5, 80), rng=rng)
            for _ in range(rng.randint(1, 4)):
                A = un_cambio(A, rng)
            if det_entero(A) != 4 or tipo_dynkin_algebraico(A) != "no positiva":
                continue
        if conexa(A) and not tipo_dynkin_algebraico(A).startswith("D"):
            return A


def main(N=2000, semilla=31415):
    rng = random.Random(semilla)
    t0 = time.time()
    errores = 0
    print(f"{'categoría':10s} {'casos':>6s} {'errores':>8s}  pasos de rechazo")
    for cat in ("A", "E", "D+1", "densa+1", "det4"):
        pasos, mal = Counter(), 0
        for _ in range(N):
            A = generar(cat, rng)
            r = clasificar_D(Bigrafica.desde_matriz(A))
            mal += r.es_D
            pasos[r.caso] += 1
        errores += mal
        print(f"{cat:10s} {N:6d} {mal:8d}  " + "; ".join(f"{k}: {v}" for k, v in pasos.most_common()))
    print(f"total {5 * N} casos, {errores} falsos positivos, {time.time() - t0:.0f} s")
    return errores


if __name__ == "__main__":
    sys.exit(1 if main(*map(int, sys.argv[1:])) else 0)
