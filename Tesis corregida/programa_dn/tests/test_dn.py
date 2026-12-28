"""Pruebas del clasificador contra el criterio algebraico (pytest)."""
import random
import pytest
from dn import Bigrafica, clasificar_D, es_tipo_D, tipo_dynkin_algebraico
from dn.generador import aleatoria, perturbar, cartan_dynkin
from dn.criterio_algebraico import es_tipo_D_algebraico


def _comparar(A):
    try:
        bg = Bigrafica.desde_matriz(A)
    except ValueError:  # aristas dobles: la forma no es positiva
        assert not es_tipo_D_algebraico(A) if abs(A).max() <= 2 else True
        return
    assert es_tipo_D(bg) == es_tipo_D_algebraico(A), (tipo_dynkin_algebraico(A), bg)


def test_ejemplos_de_la_tesis():
    G1 = Bigrafica(range(1, 11),
                   solidas=[(1, 2), (1, 4), (2, 5), (2, 6), (3, 4), (3, 6), (3, 5), (3, 7), (5, 10), (5, 9), (7, 8)],
                   punteadas=[(2, 3), (4, 7), (5, 6), (9, 10)])
    G2 = Bigrafica(range(1, 7),
                   solidas=[(1, 4), (1, 3), (2, 3), (3, 5), (4, 6), (4, 2), (5, 6)],
                   punteadas=[(1, 2), (3, 6), (4, 5)])
    assert es_tipo_D(G1) and es_tipo_D(G2)


def test_contraejemplo_regla_de_paridad():
    G = Bigrafica(range(1, 6), solidas=[(1, 2), (2, 3), (3, 4), (4, 1), (2, 5)], punteadas=[(1, 5)])
    assert not es_tipo_D(G)
    assert tipo_dynkin_algebraico(G.matriz()) == "no positiva"


@pytest.mark.parametrize("n", range(4, 13))
def test_diagrama_Dn(n):
    assert es_tipo_D(Bigrafica.desde_matriz(cartan_dynkin("D", n)))


@pytest.mark.parametrize("semilla", range(20))
def test_aleatorias(semilla):
    rng = random.Random(semilla)
    for _ in range(250):
        n = rng.randint(4, 14)
        tipo = rng.choice("DDDAE") if n in (6, 7, 8) else rng.choice("DDDA")
        A = aleatoria(tipo, n, rng=rng)
        _comparar(A)
        _comparar(perturbar(A, rng))


def test_espejo_denso():
    from dn.generador import espejo_denso
    from dn.criterio_algebraico import es_tipo_D_algebraico
    for n in range(6, 17, 2):
        bg = espejo_denso(n)
        assert bg.G.number_of_edges() == n * (n + 2) // 4 - 2
        assert es_tipo_D(bg) and es_tipo_D_algebraico(bg.matriz())


def test_cubico_coincide_con_criterio_algebraico():
    from dn.cubico import tipo_dynkin_cubico
    from exhaustivo_conmutacion import representantes
    for n in (4, 5):
        for A in representantes(n):
            assert tipo_dynkin_cubico(A) == tipo_dynkin_algebraico(A)
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(4, 20)
        A = aleatoria(rng.choice("AD"), n, pasos=rng.randint(5, 80), rng=rng)
        assert tipo_dynkin_cubico(A) == tipo_dynkin_algebraico(A)


def _c4_con_hojas(hojas):
    """4-ciclo a-z1-b-z2 con una sola arista punteada y una hoja en cada vértice de `hojas`."""
    solidas = [("a", "z1"), ("z1", "b"), ("b", "z2")]
    punteadas = [("z2", "a")]
    V = ["a", "z1", "b", "z2"]
    for i, h in enumerate(hojas):
        V.append(f"w{i}")
        solidas.append((h, f"w{i}"))
    return Bigrafica(V, solidas, punteadas)


def test_cuatro_ciclo():
    """El árbol SPQR de un 4-ciclo es un solo polígono; los núcleos espejo {a, b} y
    {z1, z2} se buscan aparte (observación 3.2.1)."""
    casos = {(): ("poligono", "D4"), ("z1",): ("espejo", "D5"),
             ("a",): ("espejo", "D5"), ("z1", "a"): (None, "E6")}
    for hojas, (caso, tipo) in casos.items():
        bg = _c4_con_hojas(hojas)
        r = clasificar_D(bg)
        assert tipo_dynkin_algebraico(bg.matriz()) == tipo
        assert r.es_D == (caso is not None)
        if caso:
            assert r.caso == caso
    assert clasificar_D(_c4_con_hojas(["z1"])).nucleo == ("a", "b")
    assert clasificar_D(_c4_con_hojas(["a"])).nucleo == ("z1", "z2")


def test_invariancia_conmutacion_y_permutacion():
    """La respuesta no cambia al conmutar signos en vértices y permutar vértices."""
    import numpy as np
    rng = random.Random(11)
    for _ in range(300):
        n = rng.randint(4, 16)
        A = aleatoria(rng.choice("ADDE") if n in (6, 7, 8) else rng.choice("ADD"),
                      n, pasos=rng.randint(5, 60), rng=rng)
        if rng.random() < 0.3:
            i, j = rng.sample(range(n), 2)
            A[i, j] = A[j, i] = rng.choice([v for v in (-1, 0, 1) if v != A[i, j]])
        s = np.array([rng.choice((-1, 1)) for _ in range(n)])
        p = list(range(n)); rng.shuffle(p)
        B = (A * np.outer(s, s))[np.ix_(p, p)]
        assert es_tipo_D(Bigrafica.desde_matriz(A)) == es_tipo_D(Bigrafica.desde_matriz(B))


# --- Certificados (dn/certificado.py) -----------------------------------------
def test_certificados_aleatorios():
    """Todo certificado, positivo o negativo, se verifica con aritmética entera, y
    la respuesta coincide con el criterio algebraico de Cholesky + determinante."""
    from dn.certificado import certificado, verificar
    from dn.criterio_algebraico import es_tipo_D_algebraico
    rng = random.Random(5)
    for _ in range(400):
        n = rng.randint(4, 14)
        tipo = rng.choice("ADDE") if n in (6, 7, 8) else rng.choice("ADD")
        A = aleatoria(tipo, n, pasos=rng.randint(5, 60), rng=rng)
        if rng.random() < 0.3:
            i, j = rng.sample(range(n), 2)
            A[i, j] = A[j, i] = rng.choice([v for v in (-1, 0, 1) if v != A[i, j]])
        bg = Bigrafica.desde_matriz(A)
        c = certificado(bg)
        assert verificar(bg, c)
        assert c["tipo_D"] == es_tipo_D_algebraico(bg.matriz())


def test_certificado_positivo_casos():
    """P^T A_{D_n} P = A_G en los tres tipos de núcleo y en la familia densa."""
    from dn.certificado import certificado_positivo, verificar_positivo
    from dn.generador import espejo_denso
    casos = [_c4_con_hojas(()), _c4_con_hojas(("z1",)), _c4_con_hojas(("a",)),
             espejo_denso(12)]
    for bg in casos:
        bg = bg if hasattr(bg, "G") else Bigrafica.desde_matriz(bg)
        assert verificar_positivo(bg, certificado_positivo(bg))


def test_certificado_rechaza_P_falsa():
    """La verificación no acepta una matriz cualquiera."""
    from dn.certificado import certificado_positivo, verificar_positivo
    bg = _c4_con_hojas(("z1",))
    P = certificado_positivo(bg)
    P[0][0] += 1
    assert not verificar_positivo(bg, P)


def test_linea_de_comandos(capsys):
    """python -m dn ejemplos/G2.txt --certificado clasifica y verifica."""
    from pathlib import Path
    from dn.__main__ import main
    ruta = Path(__file__).resolve().parent.parent / "ejemplos" / "G2.txt"
    main([str(ruta), "--certificado"])
    salida = capsys.readouterr().out
    assert "es de tipo D_6" in salida and "verificación: correcta" in salida
