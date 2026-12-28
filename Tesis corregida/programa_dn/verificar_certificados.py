"""Comprobación exhaustiva de los certificados (n = 4, ..., 7), módulo
isomorfismo y conmutación, con los mismos representantes que
exhaustivo_conmutacion.py.

Para cada representante se calcula el certificado de la respuesta del
algoritmo 3.1 (dn/certificado.py) y se verifica con aritmética entera:

* si la respuesta es «tipo D_n», una matriz P con det P = ±1 y
  P^T A_{D_n} P = A_G, construida con la demostración del teorema de pegado
  (sección 2.2.2.2 de la tesis);
* si es «no», un vector x != 0 con q_G(x) <= 0, o el determinante de una forma
  positiva distinto de 4.

Así el criterio de la sección 2.2.2.2 funciona como un tercer criterio algebraico, distinto del
clasificador combinatorio y del de Cholesky + determinante.

Uso: python verificar_certificados.py [n_max]
"""
import sys, time
from collections import Counter
from dn import Bigrafica
from dn.certificado import certificado, verificar
from exhaustivo_conmutacion import representantes


def main(n_max=7):
    for n in range(4, n_max + 1):
        t0 = time.time()
        total = malos = 0
        cuenta = Counter()
        for A in representantes(n):
            bg = Bigrafica.desde_matriz(A)
            c = certificado(bg)
            total += 1
            cuenta["tipo D (P verificada)" if c["tipo_D"] else c["razon"]] += 1
            if not verificar(bg, c):
                malos += 1
        print(f"n={n}: {total} representantes, {malos} certificados que no se verifican, "
              f"{time.time() - t0:.0f} s")
        for k, v in sorted(cuenta.items()):
            print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
