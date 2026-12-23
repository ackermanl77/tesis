"""Certificados verificables para la clasificación de tipo D_n.

Certificado positivo (la bigráfica G es de tipo D_n): una matriz entera P con
det P = ±1 y P^T A_{D_n} P = A_G. Se construye siguiendo la demostración del
teorema de pegado de D-núcleo (sección 2.2.2.2 de la tesis): cada vértice de G se
representa por un vector ±e_a ± e_b de Z^n, la matriz W de esos vectores cumple
W^T W = A_G y det W = ±2, y P = R^{-1} W, donde R son las raíces simples de D_n.

Certificado negativo: según el caso, un vector entero x != 0 con q_G(x) <= 0
(la forma no es positiva), el determinante de A_G (positiva con det != 4,
de modo que el tipo es otro), o las componentes conexas (G no es conexa).
Cada certificado se comprueba con aritmética entera, sin repetir el algoritmo.
"""
from __future__ import annotations
from fractions import Fraction
from math import lcm
import networkx as nx

from .clasificador import clasificar_D
from .oraculo import es_definida_positiva


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _a(bg, u, v):
    """Entrada a_uv de la matriz de G: +1 punteada, -1 sólida, 0 sin arista."""
    if not bg.G.has_edge(u, v):
        return 0
    return 1 if bg.punteada(u, v) else -1


def matriz_Dn(n):
    """Matriz de D_n con la numeración de la tesis: 1 y 2 unidos a 3, camino 3..n."""
    A = [[0] * n for _ in range(n)]
    for i in range(n):
        A[i][i] = 2
    aristas = [(0, 2), (1, 2)] + [(k, k + 1) for k in range(2, n - 1)]
    for i, j in aristas:
        A[i][j] = A[j][i] = -1
    return A


def _matmul(X, Y):
    m, k, n = len(X), len(Y), len(Y[0])
    return [[sum(X[i][t] * Y[t][j] for t in range(k)) for j in range(n)] for i in range(m)]


def _T(X):
    return [list(r) for r in zip(*X)]


def _det_entero(M):
    """Determinante exacto (Bareiss) de una matriz entera cuadrada."""
    M = [list(r) for r in M]
    n = len(M)
    signo, prev = 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    signo = -signo
                    break
            else:
                return 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return signo * M[n - 1][n - 1]


# ---------------------------------------------------------------------------
# Descomposición en pegado de D-núcleo (a partir del resultado del algoritmo)
# ---------------------------------------------------------------------------
class _Pieza:
    """Una bigráfica F_i dada por sus vértices y una función de estilos."""

    def __init__(self, vertices, estilo):
        self.V = list(vertices)
        self.estilo = estilo          # (u, v) -> +1, -1 o 0

    def grafica(self):
        G = nx.Graph()
        G.add_nodes_from(self.V)
        for i, u in enumerate(self.V):
            for v in self.V[i + 1:]:
                if self.estilo(u, v):
                    G.add_edge(u, v)
        return G


def _estilo_triangulo(bg, a, b, c):
    """Estilo de ab que hace impar (número de punteadas) al triángulo abc."""
    punteadas = (_a(bg, a, c) == 1) + (_a(bg, b, c) == 1)
    return 1 if punteadas % 2 == 0 else -1


def descomponer(bg, res=None):
    """Devuelve (x, piezas): el ciclo núcleo x_1..x_h y las bigráficas F_1..F_h
    de un pegado de D-núcleo igual a G. Requiere que G sea de tipo D_n."""
    res = res or clasificar_D(bg)
    if not res.es_D:
        raise ValueError("la bigráfica no es de tipo D_n")
    G = bg.G
    base = lambda u, v: _a(bg, u, v)

    if res.caso == "espejo degenerado":
        x1, x2 = res.nucleo
        z = res.detalle["centro"]
        s = _estilo_triangulo(bg, x1, x2, z)
        e1 = lambda u, v, s=s: s if {u, v} == {x1, x2} else base(u, v)
        F1 = _Pieza(G.nodes, e1)
        F2 = _Pieza([x1, x2], lambda u, v, s=s: -s if {u, v} == {x1, x2} else 0)
        return [x1, x2], [F1, F2]

    B = set(res.detalle["bloque"])
    N = list(res.nucleo)
    # Colgantes: componentes de G sin las aristas internas de B.
    Gp = G.copy()
    Gp.remove_edges_from([(u, v) for u, v in G.edges if u in B and v in B])
    colgante = {v: nx.node_connected_component(Gp, v) for v in B}

    if res.caso == "espejo":
        a, b = N
        lados = list(nx.connected_components(G.subgraph(B - {a, b})))
        Ks, estilos = [], []
        for S in lados:
            c = next(iter(S))
            Ks.append(set(S) | {a, b})
            estilos.append(_estilo_triangulo(bg, a, b, c))
        if len(lados) == 1:
            Ks.append({a, b})
            estilos.append(-estilos[0])
        assert estilos[0] == -estilos[1]
        piezas = []
        for K, s in zip(Ks, estilos):
            V = set(K)
            for v in K - {a, b}:
                V |= colgante[v]
            piezas.append(_Pieza(V, lambda u, v, s=s: s if {u, v} == {a, b} else base(u, v)))
        return [a, b], piezas

    # Núcleo poligonal: B[N] es el ciclo H.
    H = G.subgraph(N)
    ciclo = [N[0]]
    previo = None
    while len(ciclo) < len(N):
        sig = next(w for w in H.neighbors(ciclo[-1]) if w != previo and w not in ciclo)
        previo = ciclo[-1]
        ciclo.append(sig)
    h = len(ciclo)
    pos = {x: i for i, x in enumerate(ciclo)}
    K = [{ciclo[i], ciclo[(i + 1) % h]} for i in range(h)]
    for C in nx.connected_components(G.subgraph(B - set(N))):
        unidos = {x for c in C for x in G.neighbors(c) if x in pos}
        i, j = sorted(pos[x] for x in unidos)
        k = i if (j - i) == 1 else j          # par consecutivo (j, 0) si i = 0, j = h-1
        K[k] |= set(C)
    piezas = []
    for i in range(h):
        V = set(K[i])
        for v in K[i] - set(ciclo):
            V |= colgante[v]
        piezas.append(_Pieza(V, base))
    return ciclo, piezas


# ---------------------------------------------------------------------------
# Representación por vectores de Z^n
# ---------------------------------------------------------------------------
def _arbol_de_pieza(F, etiqueta):
    """Representación de una bigráfica de tipo A como bigráfica de línea de un
    árbol (corolario de la sección 2.1.2.3): devuelve, para cada vértice, un dict
    coordenada -> signo, y para cada vértice que no es de corte su coordenada hoja."""
    G = F.grafica()
    bloques = [list(b) for b in nx.biconnected_components(G)]
    vec = {v: {} for v in F.V}
    for k, b in enumerate(bloques):
        v0 = b[0]
        X = {v0} | {u for u in b[1:] if F.estilo(v0, u) == 1}
        for v in b:
            vec[v][(etiqueta, "b", k)] = 1 if v in X else -1
    hoja = {}
    for v in F.V:
        if len(vec[v]) == 1:
            hoja[v] = (etiqueta, "h", v)
            vec[v][hoja[v]] = 1
        assert len(vec[v]) == 2, "la pieza no es de tipo A"
    return vec, hoja


def representacion(bg, res=None):
    """Vectores w_v (dict coordenada -> ±1) con <w_u, w_v> = a_uv para todo u, v."""
    x, piezas = descomponer(bg, res)
    h = len(x)
    reps = [_arbol_de_pieza(F, i) for i, F in enumerate(piezas)]
    nucleo = set(x)
    w = {}
    for i, F in enumerate(piezas):
        vec, _ = reps[i]
        for v in F.V:
            if v not in nucleo:
                w[v] = dict(vec[v])
    for i, xi in enumerate(x):
        w[xi] = {}
        for j in ((i - 1) % h, i):            # x_i está en F_{i-1} y en F_i
            vec, hoja = reps[j]
            for c, s in vec[xi].items():
                if c != hoja.get(xi):
                    w[xi][c] = s
    return w


def certificado_positivo(bg, res=None):
    """Matriz entera P (lista de listas, columnas en el orden bg.vertices())
    con det P = ±1 y P^T A_{D_n} P = A_G."""
    V = bg.vertices()
    n = len(V)
    w = representacion(bg, res)
    coords = sorted({c for v in V for c in w[v]}, key=repr)
    if len(coords) != n:
        raise AssertionError("la representación no tiene n coordenadas")
    idx = {c: i for i, c in enumerate(coords)}
    W = [[0] * n for _ in range(n)]
    for j, v in enumerate(V):
        for c, s in w[v].items():
            W[idx[c]][j] = s
    # P = R^{-1} W, resolviendo R p = w columna por columna (R triangular salvo 1, 2).
    P = [[0] * n for _ in range(n)]
    for j in range(n):
        col = [W[i][j] for i in range(n)]
        p = [0] * n
        p[n - 1] = -col[n - 1]
        for k in range(n - 2, 1, -1):         # coordenadas 3..n-1 (índices 2..n-2)
            p[k] = p[k + 1] - col[k]
        s1, s2 = col[0] - col[1] + p[2], -col[0] - col[1] + p[2]
        if s1 % 2 or s2 % 2:
            raise AssertionError("columna fuera de la red D_n")
        p[0], p[1] = s1 // 2, s2 // 2
        for i in range(n):
            P[i][j] = p[i]
    return P


def verificar_positivo(bg, P) -> bool:
    A = [list(map(int, r)) for r in bg.matriz()]
    D = matriz_Dn(len(A))
    return abs(_det_entero(P)) == 1 and _matmul(_matmul(_T(P), D), P) == A


# ---------------------------------------------------------------------------
# Certificados negativos
# ---------------------------------------------------------------------------
def vector_no_positivo(A):
    """Si A no es definida positiva, un vector entero x != 0 con x^T A x <= 0;
    si lo es, None. Eliminación simétrica con fracciones."""
    n = len(A)
    S = [[Fraction(int(A[i][j])) for j in range(n)] for i in range(n)]
    E = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for k in range(n):
        d = S[k][k]
        if d <= 0:
            fila = E[k]
            m = lcm(*[f.denominator for f in fila])
            return [int(f * m) for f in fila]
        for i in range(k + 1, n):
            f = S[i][k] / d
            if f:
                for j in range(n):
                    S[i][j] -= f * S[k][j]
                for j in range(n):
                    S[j][i] -= f * S[j][k]
                for j in range(n):
                    E[i][j] -= f * E[k][j]
    return None


def certificado(bg):
    """Certificado de la respuesta del algoritmo 3.1 para la bigráfica bg."""
    res = clasificar_D(bg)
    if res.es_D:
        return {"tipo_D": True, "P": certificado_positivo(bg, res)}
    G = bg.G
    if not nx.is_connected(G):
        return {"tipo_D": False, "razon": "no conexa",
                "componentes": [sorted(c, key=str) for c in nx.connected_components(G)]}
    A = [list(map(int, r)) for r in bg.matriz()]
    if len(A) < 4:
        return {"tipo_D": False, "razon": "n < 4"}
    x = vector_no_positivo(A)
    if x is not None:
        return {"tipo_D": False, "razon": "no positiva", "x": x}
    det = _det_entero(A)
    if det == 4:
        raise AssertionError("positiva con det 4 y el algoritmo dijo que no: contradice el teorema 3.2.2")
    return {"tipo_D": False, "razon": "positiva con det != 4", "det": det}


def verificar(bg, cert) -> bool:
    """Comprueba un certificado con aritmética entera."""
    A = [list(map(int, r)) for r in bg.matriz()]
    n = len(A)
    if cert["tipo_D"]:
        return verificar_positivo(bg, cert["P"])
    r = cert["razon"]
    if r == "no conexa":
        return len(cert["componentes"]) > 1 and not nx.is_connected(bg.G)
    if r == "n < 4":
        return n < 4
    if r == "no positiva":
        x = cert["x"]
        return any(x) and sum(x[i] * A[i][j] * x[j] for i in range(n) for j in range(n)) <= 0
    if r == "positiva con det != 4":
        return es_definida_positiva(A) and _det_entero(A) == cert["det"] != 4
    return False
