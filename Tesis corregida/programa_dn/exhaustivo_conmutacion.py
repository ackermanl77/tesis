"""Comprobación exhaustiva con n = 6 y n = 7 vértices, módulo isomorfismo y conmutación.

Hay 3^15 (más de 14 millones) bigráficas con 6 vértices etiquetados, demasiadas
para recorrerlas una por una. Se usan dos simetrías:

* Isomorfismo: basta tomar una gráfica conexa de cada clase de isomorfismo
  (atlas de gráficas de networkx: 112 con n = 6 y 853 con n = 7). Las
  bigráficas no conexas no son de tipo D_n.
* Conmutación: cambiar el estilo de todas las aristas que inciden en un vértice
  es la Z-equivalencia x_v -> -x_v, que no cambia el tipo Dynkin. Fijando un
  árbol generador, toda bigráfica es conmutable a una en la que las aristas del
  árbol son punteadas, así que basta recorrer los 2^(m - n + 1) estilos de las
  aristas fuera del árbol.

Así se cubren todas las bigráficas con n vértices, salvo isomorfismo y
conmutación. Como la reducción supone que el clasificador da la misma
respuesta en toda la clase, a cada representante se le aplica además una
conmutación y una permutación de vértices al azar, y se comprueba que la
respuesta no cambia.
"""
import random, sys, time
from collections import Counter
import networkx as nx
import numpy as np
from networkx.generators.atlas import graph_atlas_g
from dn import Bigrafica, clasificar_D
from dn.criterio_algebraico import tipo_dynkin_algebraico


def representantes(n):
    for G in graph_atlas_g():
        if G.number_of_nodes() != n or not nx.is_connected(G):
            continue
        arbol = set(map(frozenset, nx.bfs_tree(G, 0).to_undirected().edges()))
        fuera = [e for e in G.edges() if frozenset(e) not in arbol]
        for k in range(2 ** len(fuera)):
            A = 2 * np.eye(n, dtype=int)
            for u, v in G.edges():
                A[u, v] = A[v, u] = 1            # punteadas
            for b, (u, v) in enumerate(fuera):
                if k >> b & 1:
                    A[u, v] = A[v, u] = -1       # sólidas
            yield A


def transformar(A, rng):
    """Conmutación en un conjunto aleatorio de vértices y permutación aleatoria."""
    n = len(A)
    s = np.array([rng.choice((-1, 1)) for _ in range(n)])
    B = A * np.outer(s, s)
    p = list(range(n)); rng.shuffle(p)
    return B[np.ix_(p, p)]


def main(n, semilla=2026):
    rng = random.Random(semilla)
    t0 = time.time()
    total = mal = no_inv = 0
    cuenta = Counter()
    for A in representantes(n):
        o = tipo_dynkin_algebraico(A)
        r = clasificar_D(Bigrafica.desde_matriz(A))
        r2 = clasificar_D(Bigrafica.desde_matriz(transformar(A, rng)))
        total += 1
        clave = o if o == "no positiva" else o[0]
        cuenta[(clave, r.caso if r.es_D else "rechazo")] += 1
        if r.es_D != o.startswith("D"):
            mal += 1
            if mal <= 5:
                print("DISCREPANCIA", o, r, A.tolist())
        if r2.es_D != r.es_D:
            no_inv += 1
    print(f"n={n}: {total} representantes, {mal} discrepancias con el criterio algebraico, "
          f"{no_inv} respuestas que cambian al conmutar y permutar, {time.time() - t0:.0f} s")
    for k, v in sorted(cuenta.items()):
        print(f"  criterio algebraico {k[0]:12s} clasificador {k[1]:12s} {v}")
    return mal + no_inv


if __name__ == "__main__":
    sys.exit(1 if sum(main(int(a)) for a in (sys.argv[1:] or ["6", "7"])) else 0)
