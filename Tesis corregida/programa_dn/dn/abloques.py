"""A-bloques y tipo A (Barot 1999; Abarca y Rivera 2016, Teorema 3.1).

Un A-bloque F[X, Y] es una bigráfica completa en la que dos vértices del mismo
conjunto se unen con arista punteada y dos de conjuntos distintos con arista
sólida. Una bigráfica conexa es de tipo A si y solo si todos sus bloques son
A-bloques y cada vértice de corte está en exactamente dos bloques."""
from __future__ import annotations
from collections import Counter
from itertools import combinations
import networkx as nx


def particion_A_bloque(es_punteada, B):
    """Si los vértices B con la función es_punteada(u, v) (None = sin arista)
    forman un A-bloque, devuelve (X, Y); si no, None. Costo O(|B|^2)."""
    B = list(B)
    if len(B) == 1:
        return set(B), set()
    u = B[0]
    X = {u}
    for v in B[1:]:
        p = es_punteada(u, v)
        if p is None:
            return None
        if p:
            X.add(v)
    for v, w in combinations(B, 2):
        p = es_punteada(v, w)
        if p is None or p != ((v in X) == (w in X)):
            return None
    return X, set(B) - X


def es_A_bloque(bg, B) -> bool:
    def f(u, v):
        return bg.punteada(u, v) if bg.G.has_edge(u, v) else None
    return particion_A_bloque(f, B) is not None


def bloques(bg):
    """Bloques (componentes biconexas, como conjuntos de vértices) y, para cada
    vértice, en cuántos bloques está."""
    G = bg.G
    bl = [set(b) for b in nx.biconnected_components(G)]
    cuenta = Counter(v for b in bl for v in b)
    return bl, cuenta


def es_tipo_A(bg) -> bool:
    G = bg.G
    if G.number_of_nodes() == 0 or not nx.is_connected(G):
        return False
    if G.number_of_nodes() == 1:
        return True
    bl, cuenta = bloques(bg)
    if any(c > 2 for c in cuenta.values()):
        return False
    return all(es_A_bloque(bg, b) for b in bl)
