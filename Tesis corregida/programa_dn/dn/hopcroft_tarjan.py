"""Primera fase del algoritmo de Hopcroft y Tarjan (1973), corregida.

Calcula, con una búsqueda en profundidad iterativa (sin límite de recursión):
número DFS, padre, número de descendientes ND, lowpt1, lowpt2, el orden phi de
las aristas y la lista de caminos. Todos los valores lowpt y phi se expresan en
NÚMEROS DFS, no en etiquetas de vértice; este era el error de la versión del
notebook original, que solo funcionaba si las etiquetas coincidían con el orden
de visita. Se usa para reproducir las tablas de las subsecciones 2.2.1 y 2.2.2; la descomposición
completa en componentes triconexas se obtiene con TriconnectivitySPQR de
SageMath (implementación de Gutwenger y Mutzel 2001)."""
from __future__ import annotations


def dfs_lowpt(adyacencia: dict, s):
    """adyacencia: {v: [vecinos en orden]} de una gráfica simple conexa."""
    num = {v: 0 for v in adyacencia}
    padre, nd = {s: None}, {}
    low1, low2 = {}, {}
    arcos, frondas = [], []
    cont = 0
    pila = [(s, iter(adyacencia[s]))]
    cont += 1
    num[s] = low1[s] = low2[s] = cont
    nd[s] = 1
    while pila:
        v, it = pila[-1]
        avanzo = False
        for w in it:
            if num[w] == 0:                      # arco del árbol v -> w
                arcos.append((v, w))
                padre[w] = v
                cont += 1
                num[w] = low1[w] = low2[w] = cont
                nd[w] = 1
                pila.append((w, iter(adyacencia[w])))
                avanzo = True
                break
            elif num[w] < num[v] and w != padre[v]:  # fronda v ~> w
                frondas.append((v, w))
                if num[w] < low1[v]:
                    low2[v], low1[v] = low1[v], num[w]
                elif num[w] > low1[v]:
                    low2[v] = min(low2[v], num[w])
        if avanzo:
            continue
        pila.pop()
        p = padre[v]
        if p is not None:                        # al regresar de v a su padre
            nd[p] += nd[v]
            if low1[v] < low1[p]:
                low2[p] = min(low1[p], low2[v])
                low1[p] = low1[v]
            elif low1[v] == low1[p]:
                low2[p] = min(low2[p], low2[v])
            else:
                low2[p] = min(low2[p], low1[v])
    return dict(num=num, padre=padre, nd=nd, lowpt1=low1, lowpt2=low2,
                arcos=arcos, frondas=frondas)


def orden_phi(r):
    """phi(e) de Hopcroft y Tarjan, en números DFS:
        arco v->w : 3*lowpt1(w)      si lowpt2(w) <  NUM(v)
                    3*lowpt1(w) + 2  si lowpt2(w) >= NUM(v)
        fronda v~>w: 3*NUM(w) + 1
    Devuelve las listas de adyacencia ordenadas por phi (calculado una sola vez)."""
    num, l1, l2 = r["num"], r["lowpt1"], r["lowpt2"]
    phi = {}
    for v, w in r["arcos"]:
        phi[(v, w)] = 3 * l1[w] + (0 if l2[w] < num[v] else 2)
    for v, w in r["frondas"]:
        phi[(v, w)] = 3 * num[w] + 1
    ordenada = {v: [] for v in num}
    for (v, w), _ in sorted(phi.items(), key=lambda kv: kv[1]):
        ordenada[v].append(w)
    return phi, ordenada


def caminos(r, ordenada, s):
    """Descomposición en caminos (segunda búsqueda, sobre las listas ordenadas)."""
    arcos = set(r["arcos"])
    res, actual = [], []
    pila = [(s, iter(ordenada[s]))]
    while pila:
        v, it = pila[-1]
        w = next(it, None)
        if w is None:
            pila.pop()
            continue
        actual.append((v, w))
        if (v, w) in arcos:
            pila.append((w, iter(ordenada[w])))
        else:                                    # una fronda termina el camino
            res.append(actual)
            actual = []
    return res
