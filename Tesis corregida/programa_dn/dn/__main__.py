"""Línea de comandos: python -m dn ARCHIVO [--certificado]

El archivo describe una bigráfica, una arista por renglón:

    # comentario
    1 2 S        arista sólida entre 1 y 2
    2 3 P        arista punteada entre 2 y 3
    7            vértice aislado (opcional)

Imprime si la bigráfica es de tipo D_n, el caso del teorema 3.2.2 y, con
--certificado, el certificado verificable de la respuesta.
"""
import argparse, sys
from . import Bigrafica, clasificar_D
from .certificado import certificado, verificar


def leer(ruta):
    bg = Bigrafica()
    with open(ruta, encoding="utf-8") as f:
        for num, linea in enumerate(f, 1):
            linea = linea.split("#", 1)[0].split()
            if not linea:
                continue
            if len(linea) == 1:
                bg.G.add_node(linea[0])
            elif len(linea) == 3 and linea[2].upper() in ("S", "P"):
                bg.agregar(linea[0], linea[1], linea[2].upper())
            else:
                sys.exit(f"{ruta}:{num}: se esperaba 'u v S' o 'u v P'")
    return bg


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m dn", description=__doc__.split("\n")[0])
    p.add_argument("archivo")
    p.add_argument("--certificado", action="store_true", help="imprime y verifica el certificado")
    a = p.parse_args(argv)
    bg = leer(a.archivo)
    r = clasificar_D(bg)
    n = len(bg)
    print(f"n = {n}: {'es' if r.es_D else 'no es'} de tipo D_{n} ({r.caso})")
    if r.es_D:
        print(f"núcleo: {', '.join(map(str, r.nucleo))}")
    if a.certificado:
        c = certificado(bg)
        if c["tipo_D"]:
            print("certificado: matriz P con det P = ±1 y P^T A_D P = A_G (columnas en el orden",
                  " ".join(map(str, bg.vertices())) + "):")
            for fila in c["P"]:
                print("  " + " ".join(f"{x:3d}" for x in fila))
        else:
            print("certificado:", {k: v for k, v in c.items() if k != "tipo_D"})
        print("verificación:", "correcta" if verificar(bg, c) else "FALLA")


if __name__ == "__main__":
    main()
