# programa_dn — clasificación algorítmica de bigráficas de tipo D_n

Código de la tesis *Clasificación algorítmica en gráficas de tipo D_n* (UAEM).
El mismo código aparece en el Apéndice A de la tesis (se incluye directamente
desde estos archivos con `\lstinputlisting`, así que no hay dos copias que
mantener).

## Contenido

| Archivo | Qué hace |
| --- | --- |
| `dn/bigrafica.py` | Bigráficas, matriz de Cartan y marco Φ(G) |
| `dn/criterio_algebraico.py` | Criterio algebraico exacto: D_n ⇔ positiva y det = 4 (Bareiss) |
| `dn/generador.py` | Bigráficas aleatorias de tipo A, D, E por flaciones |
| `dn/abloques.py` | A-bloques y prueba de tipo A (Corolario 2.1.23) |
| `dn/hopcroft_tarjan.py` | DFS, lowpt1, lowpt2, orden φ y caminos (Subsec. 2.2.1) |
| `dn/inflaciones.py` | Algoritmo de inflaciones (Alg. 2.1), para comparar |
| `dn/clasificador.py` | **Algoritmo principal**: bloques + árbol SPQR (Cap. 3) |
| `dn/certificado.py` | Certificados verificables: matriz P con PᵀA_D P = A_G, o testigo negativo (Sec. 2.2.2.2) |
| `dn/__main__.py` | Línea de comandos: `python -m dn archivo.txt --certificado` |
| `dn/visual.py` | Dibujos, secuencias de pasos y animaciones |
| `Ejemplos_DN.ipynb` | Cuaderno con ejemplos y cuatro opciones de visualización |
| `Ejemplos_DN.html` | El mismo cuaderno ya ejecutado, para verlo en el navegador |
| `Casos_representativos.ipynb` | Galería de 19 casos representativos (tipo D, otros tipos, no positivas), certificados, comparación de cuatro métodos y explorador interactivo con opciones |
| `Casos_representativos.html` | El mismo cuaderno ya ejecutado, para verlo en el navegador |
| `tests/test_dn.py` | Pruebas con pytest contra el criterio algebraico |
| `estres.py` | Prueba de estrés con miles de casos aleatorios |
| `exhaustivo.py` | Todas las bigráficas con n = 4 y n = 5 |
| `dn/cubico.py` | Algoritmo cúbico de Pérez, Abarca y Rivera (2018), caso simétrico, para comparar |
| `exhaustivo_conmutacion.py` | Todas las bigráficas con n = 6 y n = 7, salvo isomorfismo y conmutación |
| `verificar_certificados.py` | Certificados de todos los representantes con n = 4, …, 7 → `resultados/certificados.txt` |
| `ejemplos/G2.txt` | Ejemplo de archivo de entrada (bigráfica G2 de la subsección 2.2.2) |
| `requirements.lock` | Versiones exactas usadas para los resultados de la tesis |
| `negativos.py` | 10 000 casos negativos difíciles en cinco familias |
| `experimentos.py` | Tiempos de ejecución → `resultados/tiempos.csv` (dispersas) y `resultados/tiempos_densas.csv` (densas) |

## Instalación

Windows: ejecutar `instalar_windows.bat` (crea `.venv` e instala todo).
Linux / macOS / WSL:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[pruebas,notebook]"   # programa, pruebas y cuadernos
# solo el programa: pip install -r requirements.txt
```

`passagemath-graphs` es la parte de SageMath que contiene
`TriconnectivitySPQR`; no hace falta instalar SageMath completo. Si su
instalación falla en Windows, usar WSL (Ubuntu) con los mismos comandos.

## Uso

```python
from dn import Bigrafica, clasificar_D
G = Bigrafica(range(1, 7),
              solidas=[(1, 4), (1, 3), (2, 3), (3, 5), (4, 6), (4, 2), (5, 6)],
              punteadas=[(1, 2), (3, 6), (4, 5)])
print(clasificar_D(G))   # Resultado(es_D=True, caso='espejo', nucleo=(3, 4), ...)
```

## Cuaderno de ejemplos

```bash
jupyter lab Ejemplos_DN.ipynb             # o Casos_representativos.ipynb
```

Sin instalar nada, `Ejemplos_DN.html` y `Casos_representativos.html` se abren en cualquier navegador (las animaciones funcionan; el deslizador de la opción D y el explorador de la sección 8 solo funcionan dentro de Jupyter).

## Verificación

```bash
python entorno.py            # versiones instaladas
python -m pytest -q --cov=dn # 39 pruebas, con cobertura
python -m dn ejemplos/G2.txt --certificado   # clasifica y verifica un ejemplo
python estres.py 20000 12345 30   # 0 discrepancias esperadas
python exhaustivo.py 5       # 59 049 bigráficas, 0 discrepancias
python exhaustivo_conmutacion.py 6 7   # 4 316 y 192 817 representantes (unos 2 min)
python verificar_certificados.py 7   # 197 344 certificados, todos verificados (unos 2 min)
python negativos.py 2000     # 10 000 negativos difíciles (unos 2 min)
python experimentos.py       # tiempos con 5 instancias x 3 repeticiones (unos 5 min)
./verificar_todo.sh          # todo lo anterior salvo los tiempos -> resultados/verificacion.txt
```

`experimentos.py` guarda en `resultados/entorno_tiempos.json` las versiones y la
máquina con que se midió. Si la carpeta se sube a GitHub, basta copiar `ci/pruebas.yml` a
`.github/workflows/pruebas.yml` para que GitHub corra las pruebas en Linux y Windows con
cada cambio. (Se entrega en `ci/` porque la herramienta de copia no puede escribir carpetas
que empiezan con punto.)

## Versiones probadas

Python 3.13, numpy 2.5.3, networkx 3.7 y passagemath-graphs 10.8.17.
`requirements.txt` y `pyproject.toml` fijan la versión de passagemath-graphs, que es la
dependencia con más riesgo de cambios de interfaz.

## Licencia

Copyright (C) 2026 Rey David Gutiérrez Torres.

Este programa es software libre: puede redistribuirse y modificarse bajo los
términos de la Licencia Pública General de GNU publicada por la Free Software
Foundation, versión 3 o (a elección del usuario) cualquier versión posterior
(GPL-3.0-or-later). Se distribuye con la esperanza de que sea útil, pero SIN
GARANTÍA ALGUNA. El texto completo está en `LICENSE`.

Se eligió una licencia GPL porque el clasificador importa
`sage.graphs.connectivity.TriconnectivitySPQR` de passagemath-graphs, que se
distribuye bajo GPL-2.0-or-later; la GPL-3.0-or-later es compatible con ella.
