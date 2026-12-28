"""Comprobación exhaustiva: todas las bigráficas simples con n vértices."""
import itertools, sys
import numpy as np
from dn import Bigrafica, es_tipo_D
from dn.criterio_algebraico import tipo_dynkin_algebraico

def main(n):
    pares = list(itertools.combinations(range(n), 2))
    total = D = mal = 0
    for valores in itertools.product((-1, 0, 1), repeat=len(pares)):
        A = 2 * np.eye(n, dtype=int)
        for (i, j), a in zip(pares, valores):
            A[i, j] = A[j, i] = a
        o = tipo_dynkin_algebraico(A).startswith("D")
        r = es_tipo_D(Bigrafica.desde_matriz(A))
        total += 1; D += o; mal += (o != r)
    print(f"n={n}: {total} bigráficas, {D} de tipo D, {mal} discrepancias")
    return mal

if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1])) else 0)
