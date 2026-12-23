"""Algoritmo de inflaciones (Algoritmo 3.1 de la tesis), para comparar tiempos.

Aplica inflaciones T_rs^- mientras haya aristas punteadas. Si aparece un
coeficiente |a_ij| >= 2 la forma no es positiva. Al terminar, la bigráfica no
tiene aristas punteadas y es un diagrama de Dynkin si q es positiva."""
from __future__ import annotations
import numpy as np


def inflaciones(A, max_iter=None):
    A = np.array(A, dtype=np.int64)
    n = len(A)
    max_iter = max_iter or 120 * n * n
    for _ in range(max_iter):
        r, s = np.nonzero(np.triu(A, 1) == 1)
        if len(r) == 0:
            break
        r, s = int(r[0]), int(s[0])
        E = np.eye(n, dtype=np.int64)
        E[r, s] = -1                       # x_s <- x_s - x_r
        A = E.T @ A @ E
        if np.abs(A - np.diag(np.diag(A))).max() >= 2 or (np.diag(A) != 2).any():
            return None                    # no positiva
    else:
        return None
    return A
