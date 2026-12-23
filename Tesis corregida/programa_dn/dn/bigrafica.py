"""Bigráficas (gráficas con aristas sólidas y punteadas) y formas unitarias.

Convención de la tesis: la matriz de Cartan simétrica de la forma unitaria q es
A = 2I + sum(punteadas) - sum(sólidas); una arista sólida i-j corresponde a
q_ij = -1 y una punteada a q_ij = +1.
"""
from __future__ import annotations
from itertools import combinations
import networkx as nx
import numpy as np

SOLIDA, PUNTEADA = "S", "P"


class Bigrafica:
    """Bigráfica simple: a lo más una arista entre cada par de vértices."""

    def __init__(self, vertices=(), solidas=(), punteadas=()):
        self.G = nx.Graph()
        self.G.add_nodes_from(vertices)
        for u, v in solidas:
            self.agregar(u, v, SOLIDA)
        for u, v in punteadas:
            self.agregar(u, v, PUNTEADA)

    # --- construcción -------------------------------------------------
    def agregar(self, u, v, estilo):
        if u == v:
            raise ValueError("las bigráficas de la tesis no tienen lazos")
        if self.G.has_edge(u, v):
            raise ValueError(f"arista múltiple {u}-{v}: la forma no es positiva")
        self.G.add_edge(u, v, punteada=(estilo == PUNTEADA))

    @classmethod
    def desde_matriz(cls, A, etiquetas=None):
        """Bigráfica de una matriz de Cartan simétrica con diagonal 2."""
        A = np.asarray(A)
        n = len(A)
        etiquetas = list(etiquetas) if etiquetas is not None else list(range(1, n + 1))
        B = cls(etiquetas)
        for i, j in combinations(range(n), 2):
            a = int(A[i, j])
            if a == 0:
                continue
            if abs(a) > 1:
                raise ValueError("coeficiente |a_ij| > 1: no es bigráfica simple")
            B.agregar(etiquetas[i], etiquetas[j], PUNTEADA if a > 0 else SOLIDA)
        return B

    # --- consultas ------------------------------------------------------
    def punteada(self, u, v) -> bool:
        return self.G[u][v]["punteada"]

    def vertices(self):
        return list(self.G.nodes)

    def aristas(self):
        return [(u, v, "P" if d["punteada"] else "S") for u, v, d in self.G.edges(data=True)]

    def __len__(self):
        return self.G.number_of_nodes()

    def matriz(self):
        """Matriz de Cartan simétrica A (q(x) = x^T A x / 2)."""
        V = self.vertices()
        idx = {v: i for i, v in enumerate(V)}
        A = 2 * np.eye(len(V), dtype=int)
        for u, v, d in self.G.edges(data=True):
            s = 1 if d["punteada"] else -1
            A[idx[u], idx[v]] = A[idx[v], idx[u]] = s
        return A

    def marco(self) -> nx.Graph:
        """Gráfica subyacente Phi(G): todas las aristas como sólidas."""
        return nx.Graph(self.G.edges)

    def __repr__(self):
        return f"Bigrafica(n={len(self)}, aristas={self.aristas()})"
