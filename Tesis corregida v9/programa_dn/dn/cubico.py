"""Algoritmo cúbico de Pérez, Abarca y Rivera (Fundam. Inform. 158, 2018), caso simétrico.

Implementación propia, para comparar, de la sección 4 del artículo restringida a
matrices simétricas (bigráficas):

Etapa 1. Filtrado: diagonal 2, simetría y |a_ij| <= 1 fuera de la diagonal
         (una arista múltiple impide que la forma sea positiva). Se construye
         el arreglo g, con g[i] = 1 si alguna arista punteada termina en i.
Etapa 2. Inflaciones T_sr mientras haya una arista punteada, hasta un máximo de
         l(n) iteraciones, donde l(n) es el número de raíces positivas del
         diagrama de Dynkin simplemente enlazado con más raíces y n vértices
         (fórmula (4) del artículo). Cada inflación cuesta O(n) porque solo
         cambia el renglón y la columna r; la arista punteada siguiente se
         busca con g. Si se rebasa l(n), o aparece |a_ij| >= 2, la forma no es
         definida positiva.
Etapa 3. La bigráfica final no tiene aristas punteadas; un recorrido decide si
         es un diagrama de Dynkin y cuál.

Costo: O(n^2) iteraciones de O(n) cada una, es decir O(n^3).
"""
from __future__ import annotations
from collections import deque
import numpy as np


def cota_iteraciones(n: int) -> int:
    """l(n) de la fórmula (4) de Pérez, Abarca y Rivera (2018)."""
    if n < 4:
        return n * (n + 1) // 2
    if 6 <= n <= 8:
        return n * (15 * n - 168) + 504          # 36, 63 y 120 raíces de E6, E7, E8
    return n * (n - 1)                           # D_n


def tipo_dynkin_cubico(A, devolver_iteraciones=False):
    """Tipo Dynkin ('A5', 'D7', 'E6', ...) de una matriz de Cartan simétrica conexa,
    o 'no positiva'."""
    A = np.array(A, dtype=np.int64)
    n = len(A)
    fuera = A - 2 * np.eye(n, dtype=np.int64)
    # Etapa 1: filtrado
    if (np.diag(A) != 2).any() or (A != A.T).any() or np.abs(fuera).max(initial=0) >= 2:
        return ("no positiva", 0) if devolver_iteraciones else "no positiva"
    g = (fuera == 1).any(axis=1)                 # vértices con una arista punteada
    # Etapa 2: inflaciones
    it, limite = 0, cota_iteraciones(n)
    i = 0
    while True:
        while i < n and not g[i]:
            i += 1
        if i == n:
            break                                 # no quedan aristas punteadas
        fila = A[i].copy(); fila[i] = 0
        punteadas = np.flatnonzero(fila == 1)
        if len(punteadas) == 0:                   # g[i] desactualizado
            g[i] = False
            continue
        if it == limite:
            return ("no positiva", it) if devolver_iteraciones else "no positiva"
        s, r = i, int(punteadas[0])
        # T_sr con a_rs = +1: columna r -= columna s, luego renglón r -= renglón s
        A[:, r] -= A[:, s]
        A[r, :] -= A[s, :]
        it += 1
        fila_r = A[r].copy(); fila_r[r] = 0
        if A[r, r] != 2 or np.abs(fila_r).max() >= 2:
            return ("no positiva", it) if devolver_iteraciones else "no positiva"
        nuevas = np.flatnonzero(fila_r == 1)      # aristas punteadas que terminan en r
        g[nuevas] = True
        g[r] = len(nuevas) > 0
        i = min(i, r, int(nuevas.min()) if len(nuevas) else n)
    # Etapa 3: reconocer el diagrama de Dynkin
    t = _reconocer(A)
    return (t, it) if devolver_iteraciones else t


def _reconocer(A):
    n = len(A)
    vec = [np.flatnonzero((A[v] != 0) & (np.arange(n) != v)) for v in range(n)]
    m = sum(len(x) for x in vec) // 2
    # conexidad y árbol
    vistos, cola = {0}, deque([0])
    while cola:
        v = cola.popleft()
        for w in vec[v]:
            if int(w) not in vistos:
                vistos.add(int(w)); cola.append(int(w))
    if len(vistos) != n or m != n - 1:
        return "no positiva"
    grados = [len(x) for x in vec]
    if max(grados, default=0) > 3:
        return "no positiva"
    ramas = [v for v in range(n) if grados[v] == 3]
    if not ramas:
        return f"A{n}"
    if len(ramas) > 1:
        return "no positiva"
    u = ramas[0]
    dist = {u: 0}; cola = deque([u])
    while cola:
        v = cola.popleft()
        for w in vec[v]:
            w = int(w)
            if w not in dist:
                dist[w] = dist[v] + 1; cola.append(w)
    a2 = sum(1 for d in dist.values() if d == 2)
    a3 = sum(1 for d in dist.values() if d == 3)
    if a2 <= 1:
        return f"D{n}"
    if 6 <= n <= 8 and a2 == 2 and a3 <= 1:
        return f"E{n}"
    return "no positiva"


def es_tipo_D_cubico(A) -> bool:
    return tipo_dynkin_cubico(A).startswith("D")
