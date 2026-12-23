"""Visualización de bigráficas y del algoritmo de reconocimiento D_n.

Convenciones de color:
    arista sólida ............ negra, línea continua
    arista punteada .......... roja, línea punteada
    arista virtual ........... morada (estilo heredado) o con '?' si no hay arista real
    vértice del D-núcleo ..... dorado
    vértice de corte ......... cuadrado
    bloque que no es A-bloque  naranja, aristas gruesas
"""
from __future__ import annotations
import math
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.lines import Line2D

from .abloques import bloques, es_A_bloque
from .clasificador import clasificar_D, arbol_spqr
from .generador import cartan_dynkin, flacion
from .bigrafica import Bigrafica

NEGRO, ROJO, DORADO, NARANJA, MORADO, GRIS = "#1d2433", "#c0392b", "#f2b705", "#e67e22", "#7d3c98", "#9aa1ab"
PALETA = ["#2e86de", "#10ac84", "#8e44ad", "#16a085", "#d35400", "#2c3e50", "#c0392b", "#7f8c8d"]
COLOR_NODO = {"S": "#2e86de", "P": "#95a5a6", "R": "#10ac84"}


# ---------------------------------------------------------------------------
# Dibujo básico
# ---------------------------------------------------------------------------
def posiciones(bg, metodo="kamada", semilla=1):
    G = bg.G
    if metodo == "circular":
        return nx.circular_layout(sorted(G.nodes, key=str))
    if G.number_of_edges() == 0:
        return nx.circular_layout(G)
    try:
        return nx.kamada_kawai_layout(G)
    except Exception:
        return nx.spring_layout(G, seed=semilla)


def dibujar(bg, ax=None, pos=None, titulo="", color_arista=None, ancho_arista=None,
            vertices_dorados=(), vertices_cuadrados=(), color_vertice=None, leyenda=False):
    """Dibuja la bigráfica: sólidas negras, punteadas rojas punteadas."""
    G = bg.G
    ax = ax or plt.gca()
    pos = pos or posiciones(bg)
    color_arista = color_arista or {}
    ancho_arista = ancho_arista or {}
    for u, v, d in G.edges(data=True):
        k = frozenset((u, v))
        c = color_arista.get(k, ROJO if d["punteada"] else NEGRO)
        w = ancho_arista.get(k, 2.0)
        ls = (0, (1.2, 2.2)) if d["punteada"] else "-"
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.plot([x1, x2], [y1, y2], color=c, lw=w, ls=ls, zorder=1, solid_capstyle="round",
                dash_capstyle="round")
    for v in G.nodes:
        x, y = pos[v]
        fc = DORADO if v in vertices_dorados else (color_vertice or {}).get(v, "white")
        marker = "s" if v in vertices_cuadrados else "o"
        ax.scatter([x], [y], s=520, marker=marker, facecolor=fc, edgecolor=NEGRO, lw=1.6, zorder=2)
        ax.text(x, y, str(v), ha="center", va="center", fontsize=10, fontweight="bold", zorder=3)
    ax.set_title(titulo, fontsize=11)
    ax.set_aspect("equal")
    ax.margins(0.14)
    ax.axis("off")
    if leyenda:
        ax.legend(handles=[
            Line2D([], [], color=NEGRO, lw=2, label="sólida"),
            Line2D([], [], color=ROJO, lw=2, ls=(0, (1.2, 2.2)), label="punteada"),
            Line2D([], [], marker="o", ls="", markerfacecolor=DORADO, markeredgecolor=NEGRO,
                   markersize=11, label="núcleo"),
            Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor=NEGRO,
                   markersize=11, label="vértice de corte")],
            loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=9)
    return pos


# ---------------------------------------------------------------------------
# Opción A: una imagen con colores (bloques y núcleo)
# ---------------------------------------------------------------------------
def dibujar_resultado(bg, ax=None, pos=None):
    """Una sola figura: bloques coloreados, bloque especial en naranja, núcleo dorado."""
    r = clasificar_D(bg)
    bl, cuenta = bloques(bg)
    cortes = {v for v, c in cuenta.items() if c >= 2}
    colores, anchos = {}, {}
    for i, b in enumerate(bl):
        especial = not es_A_bloque(bg, b)
        for u, v in bg.G.subgraph(b).edges():
            k = frozenset((u, v))
            if especial:
                anchos[k] = 4.0
    nucleo = set(r.nucleo) if r.es_D else set()
    if r.es_D and r.caso == "espejo degenerado":
        nucleo = set(r.nucleo) | {r.detalle["centro"]}
    titulo = f"{'Tipo D' + str(len(bg)) if r.es_D else 'No es tipo D'}  -  {r.caso}"
    return dibujar(bg, ax=ax, pos=pos, titulo=titulo, ancho_arista=anchos,
                   vertices_dorados=nucleo, vertices_cuadrados=cortes, leyenda=True)


# ---------------------------------------------------------------------------
# Opción B: el algoritmo paso a paso
# ---------------------------------------------------------------------------
def _dibujar_arbol(ax, nodos, arbol, titulo):
    if arbol.number_of_nodes() == 0:
        ax.axis("off"); ax.set_title(titulo); return
    pos = nx.kamada_kawai_layout(arbol) if arbol.number_of_nodes() > 2 else nx.spring_layout(arbol, seed=1)
    nx.draw_networkx_edges(arbol, pos, ax=ax, width=2, edge_color=GRIS)
    for k, (x, y) in pos.items():
        nd = nodos[k]
        ax.scatter([x], [y], s=3200, color=COLOR_NODO[nd.tipo], edgecolor=NEGRO, zorder=2)
        vs = ",".join(map(str, sorted(nd.vertices(), key=str)))
        ax.text(x, y, f"{nd.tipo}\n{{{vs}}}", ha="center", va="center", fontsize=9.5, color="white",
                fontweight="bold", zorder=3)
    ax.set_title(titulo, fontsize=11); ax.axis("off"); ax.margins(0.25)


def pasos(bg):
    """Lista de (título, función que dibuja en un eje) con los pasos del algoritmo."""
    pos = posiciones(bg)
    r = clasificar_D(bg)
    bl, cuenta = bloques(bg)
    cortes = {v for v, c in cuenta.items() if c >= 2}
    no_A = [b for b in bl if not es_A_bloque(bg, b)]
    lista = []

    lista.append(("1. Bigráfica de entrada", lambda ax: dibujar(bg, ax, pos, "1. Bigráfica de entrada")))

    color_b = {}
    for i, b in enumerate(bl):
        c = NARANJA if b in no_A else PALETA[i % len(PALETA)]
        for u, v in bg.G.subgraph(b).edges():
            color_b[frozenset((u, v))] = c
    lista.append(("2. Bloques (naranja: no es A-bloque)",
                  lambda ax: dibujar(bg, ax, pos, "2. Bloques (naranja: no es A-bloque)",
                                     color_arista=color_b, vertices_cuadrados=cortes)))

    if len(no_A) == 1:
        B = no_A[0]
        nodos, arbol = arbol_spqr(bg, B)
        lista.append(("3. Árbol SPQR del bloque especial",
                      lambda ax: _dibujar_arbol(ax, nodos, arbol, "3. Árbol SPQR del bloque especial")))
    elif not no_A:
        tres = [v for v, c in cuenta.items() if c == 3]
        lista.append(("3. Todos son A-bloques: se busca el vértice en tres bloques",
                      lambda ax: dibujar(bg, ax, pos, "3. Vértice en tres bloques",
                                         color_vertice={v: NARANJA for v in tres},
                                         vertices_cuadrados=cortes)))

    nucleo = set(r.nucleo) if r.es_D else set()
    if r.es_D and r.caso == "espejo degenerado":
        nucleo |= {r.detalle["centro"]}
    final = f"4. {'Tipo D' + str(len(bg)) + ' (' + r.caso + ')' if r.es_D else 'No es tipo D: ' + r.caso}"
    anchos = {frozenset((u, v)): 4.0 for u in nucleo for v in nucleo if bg.G.has_edge(u, v)}
    lista.append((final, lambda ax: dibujar(bg, ax, pos, final, vertices_dorados=nucleo,
                                            vertices_cuadrados=cortes, ancho_arista=anchos)))
    return lista


def mostrar_pasos(bg, columnas=4, tam=4.2):
    ps = pasos(bg)
    filas = math.ceil(len(ps) / columnas)
    fig, axs = plt.subplots(filas, columnas, figsize=(tam * columnas, tam * filas))
    axs = list(getattr(axs, "flat", [axs]))
    for (titulo, f), ax in zip(ps, axs):
        f(ax)
    for ax in axs[len(ps):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def componentes_triconexas(bg, tam=3.2):
    """Dibuja cada componente triconexa del bloque especial con sus aristas virtuales."""
    bl, _ = bloques(bg)
    no_A = [b for b in bl if not es_A_bloque(bg, b)]
    if len(no_A) != 1:
        raise ValueError("la bigráfica no tiene exactamente un bloque especial")
    nodos, arbol = arbol_spqr(bg, no_A[0])
    estilos = {}
    for nd in nodos:
        if nd.tipo == "P" and len(nd.reales) == 1:
            for *_, lab in nd.virtuales:
                estilos[lab] = nd.reales[0][2]
    fig, axs = plt.subplots(1, len(nodos), figsize=(tam * len(nodos), tam))
    axs = list(getattr(axs, "flat", [axs]))
    for nd, ax in zip(nodos, axs):
        H = nx.MultiGraph()
        for u, v, p in nd.reales:
            H.add_edge(u, v, tipo="punteada" if p else "solida")
        for u, v, lab in nd.virtuales:
            H.add_edge(u, v, tipo="virtual", estilo=estilos.get(lab))
        pos = nx.circular_layout(sorted(H.nodes, key=str))
        cuenta = {}
        for u, v, d in H.edges(data=True):
            k = frozenset((u, v)); i = cuenta.get(k, 0); cuenta[k] = i + 1
            rad = 0.0 if i == 0 else 0.35 * (1 if i % 2 else -1) * ((i + 1) // 2)
            if d["tipo"] == "virtual":
                c, ls = MORADO, ((0, (1.2, 2.2)) if d.get("estilo") else "-")
            else:
                c, ls = (ROJO, (0, (1.2, 2.2))) if d["tipo"] == "punteada" else (NEGRO, "-")
            ax.annotate("", xy=pos[v], xytext=pos[u], arrowprops=dict(
                arrowstyle="-", color=c, lw=2.2, ls=ls, connectionstyle=f"arc3,rad={rad}"))
        for v, (x, y) in pos.items():
            ax.scatter([x], [y], s=650, facecolor="white", edgecolor=NEGRO, lw=1.6, zorder=4)
            ax.text(x, y, str(v), ha="center", va="center", fontsize=11, fontweight="bold", zorder=5)
        nombre = {"S": "polígono", "P": "enlace", "R": "triconexa"}[nd.tipo]
        ax.set_title(f"{nd.tipo} ({nombre})", fontsize=10, color=COLOR_NODO[nd.tipo])
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Componentes triconexas (morado = arista virtual con el estilo heredado)", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Opción C: animaciones
# ---------------------------------------------------------------------------
def animar_pasos(bg, intervalo=1600, tam=6):
    """Los pasos del algoritmo como animación (HTML con controles en Jupyter)."""
    ps = pasos(bg)
    fig, ax = plt.subplots(figsize=(tam, tam))
    def cuadro(i):
        ax.clear(); ps[i][1](ax)
    anim = animation.FuncAnimation(fig, cuadro, frames=len(ps), interval=intervalo, repeat=True)
    plt.close(fig)
    return anim


def secuencia_flaciones(tipo="D", n=6, pasos_=8, semilla=0):
    """Matrices de una cadena de flaciones desde el diagrama de Dynkin, con el par (s, r) usado."""
    import random
    import numpy as np
    rng = random.Random(semilla)
    A = cartan_dynkin(tipo, n)
    seq = [(A, None)]
    while len(seq) <= pasos_:
        s = rng.randrange(n)
        vec = [r for r in range(n) if r != s and A[r, s] != 0]
        if not vec:
            continue
        r = rng.choice(vec)
        B = flacion(A, s, r)
        if np.abs(np.delete(B[r], r)).max() <= 1:
            A = B
            seq.append((A, (s + 1, r + 1)))
    return seq


def animar_flaciones(tipo="D", n=6, pasos_=8, semilla=0, intervalo=1300, tam=5.5):
    """Animación: el diagrama D_n se transforma por flaciones; el tipo no cambia."""
    seq = secuencia_flaciones(tipo, n, pasos_, semilla)
    pos = nx.circular_layout(list(range(1, n + 1)))
    fig, ax = plt.subplots(figsize=(tam, tam))
    def cuadro(i):
        ax.clear()
        A, sr = seq[i]
        bg = Bigrafica.desde_matriz(A)
        r = clasificar_D(bg)
        tit = "Diagrama de Dynkin" if sr is None else f"Paso {i}: flación T({sr[0]},{sr[1]})"
        dibujar(bg, ax, pos, f"{tit}\n{'tipo D' if r.es_D else 'no D'} ({r.caso})",
                color_vertice={v: "#d6eaf8" for v in (sr or ())})
    anim = animation.FuncAnimation(fig, cuadro, frames=len(seq), interval=intervalo, repeat=True)
    plt.close(fig)
    return anim


# ---------------------------------------------------------------------------
# Opción D: explorador interactivo (requiere ipywidgets)
# ---------------------------------------------------------------------------
def explorar(bg):
    """Deslizador para recorrer los pasos del algoritmo dentro de Jupyter."""
    import ipywidgets as widgets
    ps = pasos(bg)
    def ver(paso):
        fig, ax = plt.subplots(figsize=(6, 6))
        ps[paso - 1][1](ax)
        plt.show()
    return widgets.interact(ver, paso=widgets.IntSlider(min=1, max=len(ps), value=1, description="Paso"))
