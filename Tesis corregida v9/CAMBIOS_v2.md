# Cambios de la versión 2 (respecto a `Tesis corregida`, v1)

Se aplicaron las ocho recomendaciones de la segunda revisión. La número 5 (experimentos)
se hizo después, en una segunda etapa; está al final de este archivo. Los números de capítulo son los del PDF.

## Recomendación 1 — Complejidad del método de inflaciones

- **Resumen, Introducción (cap. 1) y §6.4:** se eliminó la afirmación de que no se sabe si
  el método de inflaciones es polinomial. Ahora se dice que su implementación directa hace
  O(n⁶) operaciones (Pérez, Abarca y Rivera, 2018) y que hay cotas polinomiales para
  variantes del método en formas no negativas (Zając, 2020; Makuracki y Mróz, 2019).
- **Bibliografía:** entradas nuevas `Zajac2020` (Discrete Appl. Math. 283, 28–43) y
  `MakurackiMroz2019` (Linear Algebra Appl. 580, 128–165).
- **Corrección a la segunda revisión:** allí se atribuyó el artículo de Discrete Applied
  Mathematics de 2020 sobre el algoritmo de inflaciones polinomial a Simson; su autora es
  Katarzyna Zając. La tesis cita a la autora correcta.

## Recomendación 2 — Matiz sobre la complejidad lineal

- **Resumen, Introducción, cap. 6, cap. 7 y cap. 8:** el algoritmo se describe como lineal
  en el tamaño de la bigráfica, O(n + m), con ventaja asintótica solo en bigráficas
  dispersas; en las densas, con Θ(n²) aristas, ambos enfoques son cuadráticos en n.
- **Código:** nueva función `espejo_denso(n)` en `dn/generador.py`, una familia de núcleos
  espejo de tipo D_n con n(n+2)/4 − 2 aristas; prueba nueva en `tests/test_dn.py`.
- **Experimentos:** `experimentos.py` mide además esa familia densa y escribe
  `resultados/tiempos_densas.csv`. Se volvieron a correr todos los tiempos.
- **Cap. 7:** párrafo y figura nuevos (fig. 7.2) con la serie densa. Resultado honesto: con
  n = 640 y m = 102 718 el algoritmo tarda 0.84 s y la factorización de Cholesky 5 ms. Los
  tiempos de la serie dispersa se actualizaron (0.27 ms → 10.7 ms; Cholesky 0.33 s,
  31 veces más lento con n = 2 560; inflaciones 9.7 s con n = 160).

## Recomendación 3 — Trabajos relacionados

- **Sección nueva 6.5, "Relación con otras líneas de trabajo":** traducción de bigráficas a
  gráficas con signo (q positiva ⇔ λmin(S) > −2); Cameron–Goethals–Seidel–Shult (1976);
  Vijayakumar (1987) y Chawathe–Vijayakumar (1990); Greaves et al. (2015);
  Gavrilyuk et al. (2021), con la explicación de por qué su teorema no contradice la
  familia densa (allí λmin vale −1.70 con n = 10 y −1.95 con n = 80); representación
  entera y tipos A/D; Jiménez González–Mróz; reconocimiento de gráficas de líneas
  (Roussopoulos 1973, Lehot 1974, Simić 1991, Stanić 2025); Pérez–Rivera (2021).
- La novedad se formula con "hasta donde sabemos".
- La Introducción menciona la sección nueva en "Estructura de la tesis".
- **Bibliografía:** 11 entradas nuevas.

## Recomendación 4 — Rigor en la demostración

- **Lema 6.1 nuevo:** describe los pares de separación del marco Φ(B) (solo los pares
  {xᵢ, xᵢ₊₁} con |V(Kᵢ)| ≥ 3 y los pares no consecutivos de H) y, de ahí, el árbol SPQR.
  La demostración del teorema 6.2 ahora lo cita en lugar de afirmarlo.
- **Observación 6.1 nueva:** el caso h = 2 y el caso del 4-ciclo, en el que el árbol SPQR
  es un solo polígono y los núcleos espejo se revisan aparte.
- **Proposición 6.3:** el argumento de costo de EsABloque coincide ahora con el código:
  cada comprobación exitosa consume una arista distinta, así que cuesta O(k + m_B).

## Recomendación 6 — Capítulo de Hopcroft y Tarjan

- **Cap. 4 reescrito** (de 1 213 a unas 720 líneas de fuente, 9 páginas menos): resumen
  propio de pares de separación, componentes, árbol SPQR, búsqueda en profundidad, lowpt,
  orden φ y búsqueda de caminos, con remisión a Hopcroft–Tarjan y Gutwenger–Mutzel para
  las demostraciones.
- Se conservan todas las figuras y ejemplos propios (gráfica de 13 vértices, componentes de
  separación, árbol de recorrido, tabla lowpt, orden φ, caminos, componentes finales),
  y las etiquetas que se usan en otros capítulos (`cap:triconexas`, `lema:3.2`).
- Se comprobó con `dn/hopcroft_tarjan.py` que la tabla lowpt, el orden φ y los caminos
  del ejemplo coinciden con el programa.

## Recomendación 7 — Ortografía y redacción

- Correcciones en los cap. 3, 5, 7 y 8: sólida, algún, más, "del" en lugar de "de el",
  subgráfica biconexa, "Esto es", "vértice" en las tablas, "las componentes", comillas y
  guiones tipográficos (que no se veían en la fuente de la tesis). Las erratas del cap. 4
  original desaparecieron con la reescritura.
- **Observación 5.1:** "Una versión anterior de este trabajo…" → "Una regla natural, pero
  incorrecta, sería…". Se quitaron también las referencias a versiones previas en los
  cap. 7 y 8.

## Recomendación 8 — Licencia, versiones y referencias

- `programa_dn/LICENSE` (GPL-3.0-or-later) y sección "Licencia" en el README; el Apéndice A
  lo menciona. Se eligió GPL porque el código importa passagemath-graphs (GPL-2.0-or-later).
  **El autor puede cambiar la licencia si lo prefiere,** siempre que sea compatible.
- `requirements.txt` fija `passagemath-graphs==10.8.17` y acota numpy y networkx; el
  README y el Apéndice A indican las versiones probadas.
- Vo (1983) completo: Linear and Multilinear Algebra 13(2), 143–165.
- Jiménez González–Mróz y Bourneuf–Planken siguen siendo preprints de arXiv (se marcan
  como "Preprint"). Simić (1991) solo tiene la página inicial (21) en las fuentes consultadas.

## Recomendación 5 — Experimentos más sólidos (segunda etapa)

- **Exhaustivo con n = 6 y n = 7** (`exhaustivo_conmutacion.py`): una gráfica conexa por clase
  de isomorfismo (112 y 853) y, para cada una, los estilos de las aristas fuera de un árbol
  generador (las del árbol se fijan punteadas por conmutación). Son 4 316 y 192 817
  representantes que cubren todas las bigráficas de esos tamaños salvo isomorfismo y
  conmutación. 0 discrepancias con el oráculo. A cada representante se le aplicó además una
  conmutación y una permutación al azar: la respuesta nunca cambió. La tesis incluye el
  argumento de por qué el algoritmo es invariante bajo conmutación (§7.3.2).
  Resultados: `resultados/exhaustivo_n6.txt`, `resultados/exhaustivo_n7.txt`.
- **Negativos difíciles** (`negativos.py`): 2 000 casos en cada una de cinco familias (tipo A,
  tipo E, D con una entrada cambiada, densa con una entrada cambiada, y no positivas con
  determinante 4). 0 falsos positivos; 6 455 de los 10 000 se deciden en el último paso, el
  del árbol SPQR. Tabla 7.1 nueva. Resultados: `resultados/negativos.txt`.
- **Algoritmo cúbico de Pérez, Abarca y Rivera** (`dn/cubico.py`): implementación propia del
  caso simétrico de la sección 4 del artículo (filtrado, inflaciones con el arreglo g y la cota
  ℓ(n) de la fórmula (4), reconocimiento final del diagrama). Coincide con el oráculo en todos
  los representantes con n ≤ 6 y en una muestra aleatoria; prueba nueva en `tests/test_dn.py`.
- **Tiempos con repeticiones** (`experimentos.py` reescrito): 5 bigráficas por tamaño × 3
  ejecuciones; media y desviación estándar, con barras de error en las figuras 7.1 y 7.2 y
  tabla 7.3 nueva. Resultados principales (n = 2 560, dispersas): SPQR 10.2 ± 0.6 ms,
  Cholesky 272 ± 2 ms, cúbico 2.77 ± 0.14 s. Densas (n = 640): SPQR 0.85 ± 0.03 s,
  cúbico 1.70 ± 0.27 s, Cholesky 4.7 ± 0.4 ms. Pendientes en escala logarítmica:
  0.97 (SPQR), 2.16 (cúbico), 2.85 (Cholesky).
- **Texto:** la sección 7.3 se dividió en casos aleatorios, exhaustivo, negativos difíciles y
  resumen; la 7.4 se reescribió con los cuatro métodos. Se actualizaron el Resumen y las
  conclusiones. El apéndice incluye los tres programas nuevos.
- **Formato:** los números decimales se escriben con punto también dentro de fórmulas y
  tablas (opción `es-nodecimaldot` de babel), como en el resto del texto.

## Verificación

- La tesis compila sin errores ni caracteres faltantes: 103 páginas.
- 33 pruebas de pytest pasan.
