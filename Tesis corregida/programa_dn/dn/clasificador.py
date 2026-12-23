"""Reconocimiento de bigráficas de tipo Dynkin D_n con bloques y árbol SPQR.

Fundamento: una bigráfica conexa G con n >= 4 vértices es de tipo D si y solo si
es un pegado de D-núcleo (Abarca y Rivera 2016, Teorema 4.2): un ciclo
H = x_1 ... x_h con un número impar de aristas punteadas (h >= 2; con h = 2 las
dos aristas paralelas, de estilos opuestos, se cancelan) y bigráficas F_i de
tipo A que contienen la arista x_i x_{i+1} con x_i, x_{i+1} internos en F_i.

De ahí salen tres casos, que el algoritmo trata por separado:

  (a) h >= 3, o h = 2 con un bloque que no es A-bloque: G tiene exactamente un
      bloque B que no es A-bloque. B se analiza con su árbol SPQR:
        * núcleo poligonal: un nodo S (el D-núcleo) cuyas aristas virtuales van a
          nodos P con arista real; cada nodo P lleva a una hoja que es A-bloque.
          Las aristas virtuales heredan el estilo de la arista real del nodo P.
        * núcleo espejo: B = (K_1 u K_2) - x_1x_2 con K_1, K_2 A-bloques; las dos
          copias de la arista virtual x_1x_2 llevan estilos opuestos.
  (b) h = 2 degenerado: todos los bloques son A-bloques y exactamente un vértice
      z está en tres bloques, dos de ellos aristas colgantes z-x_1, z-x_2.
  En todos los casos los vértices del núcleo no pueden ser vértices de corte de G
  y todo otro vértice de corte está en exactamente dos bloques.

Costo: O(n + m) para bloques y árbol SPQR (Hopcroft y Tarjan 1973; Gutwenger y
Mutzel 2001) más O(sum |B_i|^2) = O(m) para verificar los A-bloques (un A-bloque
con k vértices tiene k(k-1)/2 aristas).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import networkx as nx

from .abloques import bloques, es_A_bloque, particion_A_bloque

try:  # SageMath completo o el paquete modular passagemath-graphs
    from sage.graphs.graph import Graph as SageGraph
    from sage.graphs.connectivity import TriconnectivitySPQR
except ImportError as e:  # pragma: no cover
    raise ImportError("Se necesita SageMath o 'pip install passagemath-graphs'") from e


@dataclass
class Resultado:
    es_D: bool
    caso: str = ""
    nucleo: tuple = ()
    detalle: dict = field(default_factory=dict)

    def __bool__(self):
        return self.es_D


# ---------------------------------------------------------------------------
# Árbol SPQR del marco de un bloque
# ---------------------------------------------------------------------------
@dataclass
class NodoSPQR:
    tipo: str                      # 'S', 'P' o 'R'
    reales: list                   # [(u, v, punteada)]
    virtuales: list                # [(u, v, etiqueta)]

    def vertices(self):
        vs = set()
        for u, v, *_ in self.reales + self.virtuales:
            vs.update((u, v))
        return vs


def arbol_spqr(bg, B):
    """Nodos del árbol SPQR del marco de la subbigráfica inducida por B y las
    aristas del árbol (pares de nodos que comparten una arista virtual)."""
    H = SageGraph(multiedges=False)
    for u, v in bg.G.subgraph(B).edges():
        H.add_edge(u, v, "real")
    comps = TriconnectivitySPQR(H).get_triconnected_components()
    tipo = {"Polygon": "S", "Bond": "P", "Triconnected": "R"}
    nodos, donde = [], {}
    for k, (t, aristas) in enumerate(comps):
        reales, virt = [], []
        for u, v, lab in aristas:
            if lab == "real":
                reales.append((u, v, bg.punteada(u, v)))
            else:
                virt.append((u, v, lab))
                donde.setdefault(lab, []).append(k)
        nodos.append(NodoSPQR(tipo[t], reales, virt))
    arbol = nx.Graph()
    arbol.add_nodes_from(range(len(nodos)))
    for lab, (i, j) in donde.items():
        arbol.add_edge(i, j, virtual=lab)
    return nodos, arbol


def _funcion_estilo(nodo, estilos_virtuales):
    """es_punteada(u, v) para la componente, con las virtuales ya estilizadas."""
    tabla = {}
    for u, v, p in nodo.reales:
        tabla[frozenset((u, v))] = p
    for u, v, lab in nodo.virtuales:
        tabla[frozenset((u, v))] = estilos_virtuales[lab]
    return lambda a, b: tabla.get(frozenset((a, b)))


def _estilo_forzado(es_punteada, a, b, vertices):
    """Estilo que debe tener a-b para que un triángulo a, b, c sea impar.

    En un A-bloque todo triángulo tiene 1 o 3 aristas punteadas (Lema 2.1.18)."""
    for c in vertices:
        if c not in (a, b):
            pac, pbc = es_punteada(a, c), es_punteada(b, c)
            if pac is None or pbc is None:
                return None
            return (1 + pac + pbc) % 2 == 1
    return None


# ---------------------------------------------------------------------------
# Núcleos posibles de un bloque que no es A-bloque
# ---------------------------------------------------------------------------
def nucleos_del_bloque(bg, B):
    """Lista de (tipo de núcleo, vértices del núcleo) compatibles con que el
    bloque B sea la parte biconexa de un pegado de D-núcleo."""
    B = set(B)
    candidatos = []

    # Núcleo espejo con un lado trivial: B = K_m - x1x2 (m >= 4).
    G = bg.G.subgraph(B)
    m = len(B)
    faltan = m * (m - 1) // 2 - G.number_of_edges()
    if faltan == 1 and m >= 4:
        a, b = next((u, v) for u in B for v in B if u != v and not G.has_edge(u, v))
        f = lambda u, v: bg.punteada(u, v) if G.has_edge(u, v) else None
        s = _estilo_forzado(f, a, b, B)
        g = lambda u, v: s if {u, v} == {a, b} else f(u, v)
        if s is not None and particion_A_bloque(g, B):
            candidatos.append(("espejo", frozenset((a, b))))

    nodos, arbol = arbol_spqr(bg, B)

    # Toda P debe tener exactamente una arista real y dos virtuales.
    estilos = {}
    for k, nd in enumerate(nodos):
        if nd.tipo == "P":
            if len(nd.reales) != 1 or len(nd.virtuales) != 2:
                return candidatos
            for _, _, lab in nd.virtuales:
                estilos[lab] = nd.reales[0][2]

    # Núcleo poligonal: estrella de profundidad 2 centrada en un nodo S.
    for c, nd in enumerate(nodos):
        if nd.tipo != "S":
            continue
        ok = True
        for p in arbol.neighbors(c):
            if nodos[p].tipo != "P" or arbol.degree(p) != 2:
                ok = False
                break
            hoja = next(x for x in arbol.neighbors(p) if x != c)
            if arbol.degree(hoja) != 1:
                ok = False
                break
            hn = nodos[hoja]
            if particion_A_bloque(_funcion_estilo(hn, estilos), hn.vertices()) is None:
                ok = False
                break
        if not ok:
            continue
        punteadas = sum(p for *_, p in nd.reales) + sum(estilos[l] for *_, l in nd.virtuales)
        if punteadas % 2 == 1:                       # condición de ciclo
            ciclo = nd.vertices()
            candidatos.append(("poligono", frozenset(ciclo)))
            if len(nodos) == 1 and len(ciclo) == 4:  # C4 = dos triángulos espejo
                # Pares de vértices opuestos: los que no son adyacentes en el
                # 4-ciclo. No se depende del orden en que networkx devuelva un ciclo.
                C = nx.Graph([(u, v) for u, v, _ in nd.reales])
                opuestos = {frozenset((u, v)) for u in C for v in C
                            if u != v and not C.has_edge(u, v)}
                assert len(opuestos) == 2
                for par in sorted(opuestos, key=lambda s: sorted(map(str, s))):
                    candidatos.append(("espejo", par))

    # Núcleo espejo con dos lados: dos nodos adyacentes sin nodo P entre ellos.
    if len(nodos) == 2 and arbol.number_of_edges() == 1 and all(n.tipo != "P" for n in nodos):
        (_, _, lab), = arbol.edges(data="virtual")   # la única arista del árbol
        a, b, _ = next(v for v in nodos[0].virtuales if v[2] == lab)
        forz = []
        for nd in nodos:
            f = _funcion_estilo(nd, {lab: None})
            forz.append(_estilo_forzado(f, a, b, nd.vertices()))
        if None not in forz and forz[0] != forz[1]:
            if all(particion_A_bloque(_funcion_estilo(nd, {lab: s}), nd.vertices())
                   for nd, s in zip(nodos, forz)):
                candidatos.append(("espejo", frozenset((a, b))))
    return candidatos


# ---------------------------------------------------------------------------
# Algoritmo principal
# ---------------------------------------------------------------------------
def clasificar_D(bg) -> Resultado:
    G = bg.G
    n = G.number_of_nodes()
    if n < 4:
        return Resultado(False, "n < 4")
    if not nx.is_connected(G):
        return Resultado(False, "no conexa")
    bl, cuenta = bloques(bg)
    if any(c > 3 for c in cuenta.values()):
        return Resultado(False, "vértice en cuatro o más bloques")
    no_A = [b for b in bl if not es_A_bloque(bg, b)]

    if not no_A:  # caso (b): núcleo espejo degenerado
        tres = [v for v, c in cuenta.items() if c == 3]
        if len(tres) != 1:
            return Resultado(False, "tipo A" if not tres else "varios vértices en tres bloques")
        z = tres[0]
        hojas = [x for x in G.neighbors(z) if G.degree(x) == 1]
        if len(hojas) >= 2:
            return Resultado(True, "espejo degenerado", tuple(hojas[:2]), {"centro": z})
        return Resultado(False, "vértice en tres bloques sin dos hojas")

    if len(no_A) > 1:
        return Resultado(False, "más de un bloque que no es A-bloque")
    if any(c == 3 for c in cuenta.values()):
        return Resultado(False, "vértice en tres bloques")
    B = no_A[0]
    cortes = {v for v in B if cuenta[v] == 2}
    for tipo, nucleo in nucleos_del_bloque(bg, B):
        if not (nucleo & cortes):
            return Resultado(True, tipo, tuple(sorted(nucleo, key=str)), {"bloque": sorted(B, key=str)})
    return Resultado(False, "el bloque especial no es un pegado de D-núcleo")


def es_tipo_D(bg) -> bool:
    return clasificar_D(bg).es_D
