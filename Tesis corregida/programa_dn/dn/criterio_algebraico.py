"""Criterio algebraico algebraico, independiente del algoritmo combinatorio.

Una forma unitaria conexa q con n >= 4 variables es de tipo D_n si y solo si su
matriz de Cartan simétrica A es definida positiva y det(A) = 4. El determinante
es invariante bajo Z-equivalencia (det P = +-1) y vale n+1 para A_n, 4 para D_n,
3, 2 y 1 para E_6, E_7 y E_8. Se usa aritmética entera exacta (Bareiss), de modo
que no hay errores de redondeo: un pivote no positivo indica que A no es
definida positiva (criterio de Sylvester).
"""
from __future__ import annotations
import networkx as nx
import numpy as np


def _bareiss(A, pivotear):
    """Eliminación de Bareiss con aritmética entera exacta.

    Sin pivoteo devuelve los menores principales líderes d_1, ..., d_k y se
    detiene en el primero <= 0 (criterio de Sylvester). Con pivoteo devuelve
    det(A), intercambiando filas cuando un pivote es cero."""
    M = [[int(x) for x in fila] for fila in A]
    n = len(M)
    if n == 0:
        return [] if not pivotear else 1
    menores, prev, signo = [], 1, 1
    for k in range(n):
        if pivotear and M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    signo = -signo
                    break
            else:
                return 0
        piv = M[k][k]
        if not pivotear:
            menores.append(piv)
            if piv <= 0:
                return menores
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        prev = piv
    return menores if not pivotear else signo * M[n - 1][n - 1]


def bareiss_pivotes(A):
    """Menores principales líderes d_1, ..., d_n de A; se detiene en el primero <= 0."""
    return _bareiss(np.asarray(A).tolist(), pivotear=False)


def det_entero(A):
    """Determinante exacto de una matriz entera cuadrada."""
    return _bareiss(np.asarray(A).tolist(), pivotear=True)


def es_definida_positiva(A) -> bool:
    m = bareiss_pivotes(A)
    return len(m) == len(A) and all(x > 0 for x in m)


def tipo_dynkin_algebraico(A) -> str:
    """Tipo Dynkin de una matriz de Cartan simétrica conexa, o 'no positiva'."""
    A = np.asarray(A)
    n = len(A)
    G = nx.from_numpy_array((A != 0).astype(int) - np.eye(n, dtype=int))
    if n and not nx.is_connected(G):
        return "no conexa"
    m = bareiss_pivotes(A)
    if len(m) < n or m[-1] <= 0:
        return "no positiva"
    d = m[-1]  # det(A)
    if d == n + 1:
        return f"A{n}"
    if d == 4 and n >= 4:
        return f"D{n}"
    if (n, d) in {(6, 3), (7, 2), (8, 1)}:
        return f"E{n}"
    raise AssertionError("determinante imposible para una forma positiva")


def es_tipo_D_algebraico(A) -> bool:
    return tipo_dynkin_algebraico(A).startswith("D")
