# Cambios de la versión 3 (respecto a `Tesis corregida v2`)

Para cada punto se indica primero si aplica a esta tesis.

## 1. Estilo de citas — aplicaba

`natbib` estaba en modo numérico (`numbers`), pero `apalike` es un estilo autor-año: en el
texto aparecían números ([28]) y la bibliografía salía sin números, con formato
"Autor (año)", de modo que no había forma de encontrar la referencia [28].

- Se cambió `\bibliographystyle{apalike}` por `plainnat`: es numérico, compatible con
  natbib, ordena alfabéticamente y muestra el DOI. Ahora la lista está numerada [1]–[44].
- Se eligió el estilo numérico y no el autor-año porque el texto ya nombra a los autores
  antes de cada cita ("Pérez, Abarca y Rivera [28]"); con autor-año los nombres saldrían dos veces.
- De paso: "AUSLANDER and PARTER" → "Auslander and Parter" y la edición del libro de Lay.

## 2. `verificacion.txt` desactualizado — aplicaba

Decía "31 passed" y solo tenía las pruebas de la v1. Se regeneró completo con el nuevo
`verificar_todo.sh`: entorno (versiones), 35 pruebas de pytest, exhaustivo n = 4 y 5,
aleatorias (20 000 y 30 000), exhaustivo módulo conmutación n = 6 y 7, y 10 000 negativos
difíciles. Todo con 0 discrepancias, también después de los cambios al clasificador.

## 3. Referencias nuevas — las tres aplican; se verificaron en línea

- **Simson (2021), LAA 612, 223–272, DOI 10.1016/j.laa.2020.11.001.** Es la más relevante.
  Clasifica las bigráficas positivas de tipo Dₙ salvo congruencia de Gram fuerte, mediante
  el espectro de Coxeter (⌊n/2⌋ clases, con polinomio de Coxeter (tˢ+1)(tⁿ⁻ˢ+1)). Supone
  que el tipo Dynkin ya se conoce (lo obtiene con inflaciones) y no da una caracterización
  estructural. Por eso **refuerza la novedad**: la tesis resuelve el paso previo. Se añadió
  un párrafo en §6.5.
- **Mróz y Zając (2025), Documenta Math. 30(2), 245–274, DOI 10.4171/DM/994.** Tipo Dynkin
  débil y universalidad de formas Coxeter-regulares. Es tangencial; va en una frase de §6.5.
- **Fink y Rutter (2024), Computing in Geometry and Topology 3(2), 7:1–7:20, DOI
  10.57717/cgt.v3i2.44.** Mantener el árbol SPQR cuando un vértice se expande. Se añadió
  como cuarta línea de trabajo futuro (§8.2): reclasificar cuando la bigráfica cambia.
  Hay una versión previa en congreso (CIAC 2023); se cita la de revista.

## 4. Código

- **`pyproject.toml` — aplicaba.** El paquete se instala con `pip install -e ".[pruebas]"`;
  fija passagemath-graphs 10.8.17, declara la licencia GPL-3.0-or-later y reemplaza a
  `pytest.ini`. `requirements.txt` se conserva para `instalar_windows.bat`.
- **CI — aplica solo si el código se sube a GitHub.** `ci/pruebas.yml` corre las pruebas y
  el exhaustivo n = 5 en Linux y Windows con Python 3.11 y 3.13. Para activarlo hay que
  copiarlo a `.github/workflows/pruebas.yml` (no pude escribir esa carpeta en tu
  computadora porque empieza con punto). Mientras el código no esté en GitHub, no hace nada.
- **Versiones en los tiempos — aplicaba.** Nuevo `entorno.py`; `experimentos.py` guarda
  `resultados/entorno_tiempos.json`, y la §7.4 nombra las versiones y la máquina. Los
  tiempos no se volvieron a medir porque el entorno es el mismo de la v2.
- **`nx.cycle_basis(...)[0]` — aplicaba (riesgo real, aunque bajo).** Para el 4-ciclo, el
  código tomaba las posiciones 0–2 y 1–3 del ciclo, suponiendo que networkx lo devuelve en
  orden cíclico, cosa que su documentación no garantiza. Ahora los pares opuestos se
  calculan como los pares no adyacentes, sin depender del orden.
- **`arbol.edges[0, 1]` — aplicaba solo en parte.** No era un error, porque `arbol_spqr`
  numera los nodos 0, 1, … y en ese caso hay exactamente dos. Aun así se cambió por
  `(_, _, lab), = arbol.edges(data="virtual")`, que no supone los nombres y falla de forma
  clara si hubiera más de una arista.
- **Pruebas nuevas — aplicaba.** `test_cuatro_ciclo` cubre el 4-ciclo con y sin hojas:
  núcleo poligonal D₄, espejos {a, b} y {z₁, z₂} con D₅, y el rechazo con hojas en z₁ y a
  (que es E₆). `test_invariancia_conmutacion_y_permutacion` prueba 300 casos. La tabla 7.2 y
  la §7.3.1 dicen ahora 35 pruebas.

## 5. Paginación (lectura más fluida)

Se revisaron todas las páginas del PDF con un programa que mide cuánto ocupa el texto y
dónde quedan huecos grandes, y después a ojo las páginas marcadas.

- **Enunciados completos.** Teoremas, lemas, proposiciones, corolarios y definiciones ya no se
  parten entre dos páginas: si no caben al final de una página, pasan completos a la
  siguiente (paquete `needspace` y `\samepage`, en `EncabezadoTesisMSc.tex`). Los ejemplos,
  observaciones y demostraciones, que pueden ser largos, sí pueden continuar en la página
  siguiente, pero su título ya no queda solo al pie. También se evitan las líneas sueltas
  al inicio o al final de una página (viudas y huérfanas).
- **Hoja en blanco** después de la lista de figuras: eliminada (`\cleardoublepage` →
  `\clearpage`; la tesis usa `openany`).
- **16 saltos de página manuales** (`\newpage`) en los capítulos 2 y 3 dejaban páginas a
  medio llenar: se quitaron. Antes de los subtítulos en negrita se pone `\needspace` para
  que no queden solos al pie.
- **Figuras flotantes.** Las figuras con `[H]` o `[h]` obligaban a dejar huecos grandes cuando
  no cabían; ahora usan `[!htbp]` y LaTeX las acomoda arriba, abajo o en la página siguiente.
  La única referencia de tipo "la tabla siguiente" se cambió por su número (tabla 4.1).
- **Páginas casi vacías al final de capítulo** (con 1 a 3 renglones): se corrigieron las del
  capítulo 2 (la lista de matrices de E₆–E₈ ahora puede continuar en la otra página), del
  capítulo 4 (la figura 4.6 va después del último párrafo) y del capítulo 7 (las figuras 7.1
  y 7.2 son un poco más bajas).

Quedan páginas incompletas solo donde es normal: la última de cada capítulo, la última de
la bibliografía y del apéndice, y páginas que tienen solo figuras.

## 6. Versión sin código fuente

- `tesis/TesisMSc_sin_codigo.tex` → `tesis/TesisMSc_sin_codigo.pdf` (76 páginas). Es la
  misma tesis sin el apéndice A. No es una copia: solo define `\sincodigo` y carga
  `TesisMSc.tex`, así que cualquier corrección futura al texto aparece en las dos versiones.
- Las dos frases que remitían al apéndice (en la Introducción y al inicio del capítulo 7)
  dicen en esta versión que el código se entrega en formato electrónico junto con la tesis.
- Se compila igual: `latexmk -lualatex TesisMSc_sin_codigo.tex`.

## Verificación

- La tesis compila sin errores ni caracteres faltantes: 103 páginas (76 sin el código).
- 35 pruebas de pytest pasan; `resultados/verificacion.txt` está regenerado.
