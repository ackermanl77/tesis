"""Tiempos de ejecución: clasificador SPQR frente a métodos algebraicos.

Para cada tamaño n se generan INSTANCIAS bigráficas distintas de tipo D_n y cada
método se ejecuta REPETICIONES veces sobre cada una; se reportan la media y la
desviación estándar de las INSTANCIAS x REPETICIONES mediciones (en segundos).

Métodos:
  spqr        algoritmo de la tesis (dn.clasificador.es_tipo_D);
  cubico      algoritmo cúbico de Pérez, Abarca y Rivera (2018), dn.cubico;
  cholesky    factorización de Cholesky en punto flotante (LAPACK) y determinante;
  inflaciones algoritmo de inflaciones ingenuo (solo n <= 160, una ejecución
              por instancia, porque crece muy rápido).

Series:
  resultados/tiempos.csv         bigráficas dispersas (4n flaciones desde D_n);
  resultados/tiempos_densas.csv  familia densa espejo_denso con vértices permutados
                                 al azar, m del orden de n^2 / 4;
  resultados/entorno_tiempos.json  versiones de Python y de las bibliotecas, y la máquina.
"""
import csv, json, os, random, statistics, time
import numpy as np
from dn import Bigrafica, es_tipo_D
from dn.cubico import es_tipo_D_cubico
from dn.generador import aleatoria, espejo_denso
from dn.inflaciones import inflaciones
from entorno import entorno

INSTANCIAS, REPETICIONES = 5, 3


def tiempo(f):
    t = time.perf_counter(); f(); return time.perf_counter() - t


def cholesky_det(A):
    L = np.linalg.cholesky(A.astype(float))          # falla si no es positiva
    return round(np.prod(np.diag(L)) ** 2) == 4


def medir(instancias, metodos):
    """instancias: lista de matrices; metodos: dict nombre -> (función(A, bg), reps, max_inst)."""
    fila = {"m": statistics.mean(int((np.count_nonzero(A) - len(A)) // 2) for A in instancias)}
    bgs = [Bigrafica.desde_matriz(A) for A in instancias]
    for nombre, (f, reps, max_inst) in metodos.items():
        if max_inst == 0:
            fila[nombre] = fila[nombre + "_de"] = float("nan")
            continue
        ts = []
        for A, bg in list(zip(instancias, bgs))[:max_inst]:
            assert f(A, bg)
            ts += [tiempo(lambda: f(A, bg)) for _ in range(reps)]
        fila[nombre] = statistics.mean(ts)
        fila[nombre + "_de"] = statistics.stdev(ts) if len(ts) > 1 else 0.0
    return fila


def guardar(ruta, filas):
    with open(ruta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader(); w.writerows(filas)


def main():
    rng = random.Random(2026)
    os.makedirs("resultados", exist_ok=True)
    # Las versiones y la máquina se guardan junto a los tiempos.
    with open("resultados/entorno_tiempos.json", "w") as f:
        json.dump({**entorno(), "instancias": INSTANCIAS, "repeticiones": REPETICIONES,
                   "semilla": 2026}, f, indent=2)
    spqr = lambda A, bg: es_tipo_D(bg)
    cub = lambda A, bg: es_tipo_D_cubico(A)
    chol = lambda A, bg: cholesky_det(A)
    infl = lambda A, bg: inflaciones(A) is not None

    dispersas = []
    for n in [10, 20, 40, 80, 160, 320, 640, 1280, 2560]:
        inst = [aleatoria("D", n, pasos=4 * n, rng=rng) for _ in range(INSTANCIAS)]
        fila = {"n": n, **medir(inst, {
            "spqr": (spqr, REPETICIONES, INSTANCIAS),
            "cubico": (cub, REPETICIONES, INSTANCIAS),
            "cholesky": (chol, REPETICIONES, INSTANCIAS),
            "inflaciones": (infl, 1, 3 if n <= 160 else 0)})}
        dispersas.append(fila); print(fila, flush=True)
    guardar("resultados/tiempos.csv", dispersas)

    densas = []
    for n in [10, 20, 40, 80, 160, 320, 640]:
        base = espejo_denso(n).matriz()
        inst = []
        for _ in range(INSTANCIAS):
            p = list(range(n)); rng.shuffle(p)
            inst.append(base[np.ix_(p, p)])
        fila = {"n": n, **medir(inst, {
            "spqr": (spqr, REPETICIONES, INSTANCIAS),
            "cubico": (cub, REPETICIONES, INSTANCIAS),
            "cholesky": (chol, REPETICIONES, INSTANCIAS)})}
        densas.append(fila); print(fila, flush=True)
    guardar("resultados/tiempos_densas.csv", densas)


if __name__ == "__main__":
    main()
