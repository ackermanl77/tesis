"""Prueba de estrés: compara el clasificador con el criterio algebraico en muchos casos."""
import random, sys, time
from collections import Counter
from dn import Bigrafica, clasificar_D
from dn.generador import aleatoria, perturbar
from dn.criterio_algebraico import tipo_dynkin_algebraico

def main(N=20000, semilla=12345, nmax=30):
    rng = random.Random(semilla)
    casos, errores = Counter(), 0
    t0 = time.time()
    for k in range(N):
        n = rng.randint(4, nmax)
        tipo = rng.choice("DDDAE") if n in (6, 7, 8) else rng.choice("DDDA")
        A = aleatoria(tipo, n, pasos=rng.randint(5, 120), rng=rng)
        for _ in range(rng.choice([0, 0, 1, 2])):
            A = perturbar(A, rng)
        bg = Bigrafica.desde_matriz(A)
        r = clasificar_D(bg)
        o = tipo_dynkin_algebraico(A)
        esperado = o.startswith("D")
        casos[(o[0] if o[0] in "ADE" else o, r.caso if r.es_D else "rechazo")] += 1
        if r.es_D != esperado:
            errores += 1
            if errores <= 5:
                print("DISCREPANCIA", o, r, bg.aristas())
    print(f"{N} casos, {errores} discrepancias, {time.time()-t0:.1f} s")
    for k, v in sorted(casos.items(), key=str):
        print(k, v)
    return errores

if __name__ == "__main__":
    sys.exit(1 if main(*map(int, sys.argv[1:])) else 0)
