# Historial de cambios de la tesis

Este archivo reúne en uno solo los registros de cambios de todas las versiones, de la más reciente (v17) a la primera (v1). Cada sección conserva el texto original de su registro; los nombres de archivo y la numeración de capítulos que menciona cada sección son los de esa versión.

- [V17](#v17-cambios-de-la-v17-respecto-a-la-v16): Cambios de la v17 respecto a la v16
- [V16](#v16-cambios-de-la-v16-respecto-a-la-v15): Cambios de la v16 respecto a la v15
- [V15](#v15-cambios-de-la-v15-respecto-a-la-v14): Cambios de la v15 respecto a la v14
- [V14](#v14-cambios-de-la-v14-respecto-a-la-v13): Cambios de la v14 respecto a la v13
- [V13](#v13-cambios-de-la-v13-respecto-a-la-v12): Cambios de la v13 respecto a la v12
- [V12](#v12-cambios-de-la-v12-respecto-a-la-v11): Cambios de la v12 respecto a la v11
- [V11](#v11-cambios-de-la-v11-respecto-a-la-v10): Cambios de la v11 respecto a la v10
- [V10](#v10-cambios-de-la-v10-respecto-a-la-v9): Cambios de la v10 respecto a la v9
- [V9](#v9-cambios-de-la-v9-respecto-a-la-v8): Cambios de la v9 respecto a la v8
- [V8](#v8-cambios-de-la-v8-respecto-a-la-v7): Cambios de la v8 respecto a la v7
- [V7](#v7-cambios-de-la-v7-respecto-a-la-v6): Cambios de la v7 respecto a la v6
- [V6](#v6-cambios-de-la-v6-respecto-a-la-v5): Cambios de la v6 respecto a la v5
- [V5](#v5-cambios-de-la-v5-respecto-a-la-v4): Cambios de la v5 respecto a la v4
- [V4](#v4-cambios-de-la-versión-4-respecto-a-tesis-corregida-v3): Cambios de la versión 4 (respecto a `Tesis corregida v3`)
- [V3](#v3-cambios-de-la-versión-3-respecto-a-tesis-corregida-v2): Cambios de la versión 3 (respecto a `Tesis corregida v2`)
- [V2](#v2-cambios-de-la-versión-2-respecto-a-tesis-corregida-v1): Cambios de la versión 2 (respecto a `Tesis corregida`, v1)
- [V1](#v1-cambios-respecto-a-la-versión-original-5-de-marzo-de-2024): Cambios respecto a la versión original (5 de marzo de 2024)

---

## V17: Cambios de la v17 respecto a la v16

Termina de quitar el término «oráculo», ahora también del programa.

### Programa

- `dn/oraculo.py` pasa a llamarse `dn/criterio_algebraico.py`.
- Funciones renombradas:
  - `tipo_dynkin_oraculo` pasa a `tipo_dynkin_algebraico`;
  - `es_tipo_D_oraculo` pasa a `es_tipo_D_algebraico`.
- Se actualizaron todas las importaciones y menciones:
  - `dn/__init__.py` y `dn/certificado.py`;
  - `exhaustivo.py`, `exhaustivo_conmutacion.py`, `estres.py`, `negativos.py` y
    `verificar_certificados.py`;
  - las pruebas, `README.md` y los textos de `resultados/`.
- En los dos cuadernos (`Ejemplos_DN` y `Casos_representativos`), la clave `'oraculo'` pasa a
  `'algebraico'`. Se volvieron a ejecutar los dos y se regeneró su `.html`.

### Tesis

- Tabla de módulos (sección 4.1), anexo A.4 y etiqueta `sec:oraculo`, que pasa a
  `sec:criterio-algebraico`.
- La primera columna de la tabla de módulos se ensanchó (de 4.2 a 4.9 cm) para que quepa
  `criterio_algebraico.py`.

### Comprobaciones

- Las 39 pruebas pasan.
- `verificar_certificados.py` da los mismos resultados que antes.
- `exhaustivo.py 5` cubre 59 049 bigráficas y no encuentra discrepancias.
- Los dos cuadernos se ejecutan sin errores.
- `TesisLic` (170 páginas) y `TesisLic_sin_codigo` (126) compilan sin errores ni
  referencias indefinidas.
- Ningún enunciado queda partido entre dos páginas.

---

## V16: Cambios de la v16 respecto a la v15

Revisión de ortografía y de terminología. Se hicieron tres pasadas sobre todos los capítulos,
el resumen, el abstract y el anexo:

1. **Términos frente a la literatura.** Se compararon contra los artículos y libros de
   `Libros y articulos`:
   - Abarca Sotelo (2011), Abarca y Rivera (2014, 2016) y Pérez, Abarca y Rivera (2018).
   - Pérez y Rivera (2018), Barot, Jiménez y de la Peña (2019), Jiménez González y Mróz (2023)
     y Mróz y Zając (2025).
   - Hopcroft y Tarjan (1973), Gutwenger y Mutzel (2001) y Vo (1983).
   - Las notas manuscritas de componentes triconexas y del recorrido en profundidad.
2. **Ortografía.** Se usó hunspell con el diccionario es_MX sobre las fuentes y el PDF.
3. **Gramática y puntuación.** Se usó LanguageTool 6.6 (español). Cada aviso se revisó a mano:
   la mayoría eran falsos positivos causados por las fórmulas.

No se encontraron palabras mal escritas. Lo que cambió:

### Terminología

| Antes | Ahora | Motivo |
| --- | --- | --- |
| «oráculo (algebraico)» (13 veces, incluidos los títulos de la sección 4.2 y del anexo) | «criterio algebraico» o «verificación» | «Oráculo» no aparece en ninguna referencia; la prueba es el criterio de Sylvester más el determinante, que la literatura llama así |
| «matriz de Cartan» de una bigráfica o forma (7) | «matriz asociada» | Es la matriz $A_q$ definida en la sección 2.1.1. En la literatura «matriz de Cartan» se reserva para los diagramas de Dynkin, y la matriz general se llama «cuasi-Cartan» |
| «vértice(s) de corte» (26) | «punto(s) de articulación» | Es el término de Abarca Sotelo (2011), de Abarca y Rivera (2014) y de la propia tesis en la sección 2.2.1; antes se usaban los dos |
| «búsqueda en profundidad» y «la búsqueda» (15) | «recorrido en profundidad» | Es el término de Abarca y Rivera (2014), citado en ese mismo lugar, de Abarca Sotelo (2011) y de las notas; antes se usaban los dos. «Búsqueda de caminos» y «búsqueda de aristas» no cambian |
| «ciclo desbalanceado» (3) | «ciclo no balanceado» | Se unifica con «no balanceadas», que ya se usaba en el capítulo 3 y en la Discusión |
| «equivale a la de un diagrama de Dynkin» (Resumen); «is equivalent» (Abstract) | «es $\mathbb{Z}$-equivalente a la forma de…»; «is $\mathbb{Z}$-equivalent» | Es la relación exacta del teorema de Gabriel y Roiter |

Se conservan, porque son las traducciones directas de la literatura:
- «bigráfica» (*bigraph*);
- «$\DynA$-bloque» (*A-block*) y «$\DynD$-núcleo» y «pegado» (*D-core gluing*);
- «marco» (*frame*), «extensión espejo» (*mirror*) y «estilo» de una arista (*style*);
- «ensamble de árbol» (*tree assemblage*) y «flación»;
- «par de separación», «arista virtual», «polígono» y «enlace» (*bond*).

«Certificado» viene de la literatura de algoritmos certificadores y también se conserva.

### Ortografía y redacción

- Concordancia: «del/en el \hyperref…{subsección…}» pasa a «de la/en la subsección» (5 lugares,
  heredados del reagrupamiento de la v10).
- Anglicismos:
  - «eventualmente contradiríamos» pasa a «tarde o temprano contradiríamos»;
  - «corre en código compilado» y «las corre automáticamente» pasan a «se ejecuta» y
    «las ejecuta»;
  - «la suma corre sobre» pasa a «la suma recorre».
- Comas en marcadores del discurso, según la Ortografía de la RAE (unos 20 lugares):
  - «por lo tanto», «por tanto», «de hecho», «en efecto» y «en particular»;
  - «Es decir que el lema» pasa a «Es decir, el lema»;
  - antes de «pero» en el capítulo 4.
- «agregar a cada una una nueva arista» pasa a «agregar a cada una de ellas una nueva arista».

### No cambian

- Los nombres de los archivos del programa (`oraculo.py` y otros), porque el anexo los cita
  tal cual.
- Las etiquetas `\label`.

### Comprobaciones

- `TesisLic` (170 páginas) y `TesisLic_sin_codigo` (126) compilan sin errores ni
  referencias indefinidas.
- Ninguno de los 46 teoremas, lemas, proposiciones, corolarios y definiciones queda partido
  entre dos páginas.
- Una segunda pasada de LanguageTool sobre la v16 solo deja falsos positivos (fórmulas,
  nombres de archivo y la hoja del jurado).

---

## V15: Cambios de la v15 respecto a la v14

Dos cambios de mantenimiento de las fuentes LaTeX. El PDF no cambia: el texto extraído de
`TesisLic.pdf` es idéntico al de la v14, con la misma paginación (170 y 126 páginas).

### Archivos de los capítulos

Las carpetas `Kap0`…`Kap7` se renombraron según la numeración de capítulos vigente desde la
v10, y `Kap7.tex`, que tenía dos capítulos, se separó en dos archivos.

| Antes | Ahora | Contenido |
| --- | --- | --- |
| `Kap0/Introduccion.tex` | `Cap1_Introduccion/Introduccion.tex` | Cap. 1 |
| `Kap1/Kap1.tex` | `Cap2_Fundamentacion/Sec2_1_1_FormasCuadraticas.tex` | 2.1.1 |
| `Kap2/Kap2.tex` | `Cap2_Fundamentacion/Sec2_1_2_Inflaciones.tex` | 2.1.2 |
| `Kap3/Kap3.tex` | `Cap2_Fundamentacion/Sec2_2_1_ComponentesTriconexas.tex` | 2.2.1 |
| `Kap4/Kap4.tex` | `Cap2_Fundamentacion/Sec2_2_2_TriconexasDn.tex` | 2.2.2 |
| `Kap5/Kap5.tex` | `Cap3_Metodologia/Metodologia.tex` | Cap. 3 |
| `Kap6/Kap6.tex` | `Cap4_Resultados/Resultados.tex` | Cap. 4 |
| `Kap7/Kap7.tex` (1.ª parte) | `Cap5_Conclusiones/Conclusiones.tex` | Cap. 5 |
| `Kap7/Kap7.tex` (2.ª parte) | `Cap6_Discusion/Discusion.tex` | Cap. 6 |

`TesisLic.tex` incluye los archivos nuevos; las etiquetas `\label` no cambian.

### Líneas largas

Se partieron 115 líneas de más de 500 caracteres en los capítulos, el anexo y el resumen,
cortando entre oraciones (un salto de línea dentro de un párrafo equivale a un espacio). La
línea más larga pasó de 2097 caracteres a 926 (una sola oración en la Discusión). No se
tocaron líneas con comentarios ni entornos de código.

### Coordenadas de TikZ

Las 90 coordenadas con cinco o más decimales se redondearon a dos: 22 en la sección 2.1.1,
66 en la 2.1.2 y 2 en `Figuras/dynkindiagrams.tex`. La diferencia es menor que 0.005 cm y
no se distingue en las figuras.

### Comprobaciones

- `TesisLic` (170 páginas) y `TesisLic_sin_codigo` (126) compilan sin errores ni
  referencias indefinidas.
- El texto de ambos PDF es idéntico al de la v14 página por página, así que siguen sin
  enunciados partidos.
- Se compararon por imagen las páginas 13 a 75. Solo cambian, a nivel de píxel, las cuatro
  páginas con figuras redondeadas.

---

## V14: Cambios de la v14 respecto a la v13

Aplica la propuesta del documento «Revisión de «Sugerencias de mejora» (v13)».

### Tesis

- **Número de pruebas.** La tabla de verificación del capítulo 4 decía 35 pruebas
  unitarias; son 39.
- **Bibliografía** (`BibliLic.bib`). Las claves quedan con el formato autor y año; las citas
  de los capítulos se actualizaron y no cambia lo que se imprime.

  | Antes | Ahora |
  | --- | --- |
  | `article123` | `BarotPena1999` |
  | `Ringel1985TameAA` | `Ringel1984` |
  | `Tutte2025` | `BourneufPlanken2025` |
  | `mac-lane-1937` | `MacLane1937` |
  | `tarjan-1972` | `HopcroftTarjan1972` |
  | `TricLinTimAlg` | `SageTriconexidad` |
  | `4569669` | `Tarjan1971DFS` |
  | `efalgm` | `HopcroftTarjan1973Alg447` |
  | `ept` | `HopcroftTarjan1974` |
  | `hopcroft1973` | `HopcroftTarjan1973` |
  | `10.3233/FI-2018-1653` | `PerezAbarcaRivera2018` |
  | `alma991031505829703276` | `GabrielRoiter1997` |
  | `BarotMichaelJesusJose` | `BarotJimenezPena2019` |
  | `1083313`, `10893101`, `1082941`, `jEdmonds`, `tarjan1971efficient`, `cook1970linear` | `Ariyoshi1971`, `Bruno1970`, `Kleitman1969`, `EdmondsCunningham1973`, `Tarjan1971Planarity`, `Cook1970` (no se citan) |

  Además:
  - Barot y de la Peña: nombres completos y acento en «Peña».
  - Hopcroft y Tarjan (1972) pasa a `@techreport`: autores en el orden y la forma correctos,
    Cornell University, número TR 72-140 (antes aparecía como «páginas 72–140»).
  - Lederberg (1964) pasa a `@techreport`: NASA Contractor Report CR-57029.
  - La documentación de SageMath se atribuye a «The Sage Developers».
  - Se quitaron las 14 líneas vacías.
- **Capítulo 1, ejemplo 2:** `\mathbb{A}_{4}` pasa a `\DynA_{4}`, como en el resto del texto.
- **Capítulo 6 (Discusión).** Alcance, Dependencias, Otras caracterizaciones y Trabajo futuro
  pasan de párrafos a secciones (6.1 a 6.4) y aparecen en el índice.
- **Capítulo 3, nueva subsección 3.3.1 «Un ejemplo paso a paso».** Sigue el algoritmo 3.1
  sobre G₁: bloques, `EsABloque`, caso (II), árbol SPQR σ₁ − π₁ − σ₂ − π₂ − ρ con la regla
  de estilos, núcleo poligonal {1, 2, 3, 4} y respuesta verdadera. Después muestra cómo
  rechaza la bigráfica de la observación sobre la regla de paridad (ahora con etiqueta
  `obs:paridad`). Todos los datos se comprobaron con el programa.
- **Anexo:** la instrucción de instalación es `pip install -e .[pruebas,notebook]`.

### Programa

- **Bareiss en una sola función.** `oraculo._bareiss` hace la eliminación; `bareiss_pivotes`
  (menores principales, sin pivoteo) y la nueva `det_entero` (determinante, con pivoteo) la
  usan. `certificado._det_entero` se eliminó y `certificado` importa `det_entero`.
- **`requirements.txt`** contiene solo numpy, networkx y passagemath-graphs. Las pruebas y
  los cuadernos se instalan con los extras de `pyproject.toml`.
- **`instalar_windows.bat`** instala con `pip install -e ".[pruebas,notebook]"`.
- `README.md`, `LEEME.md` y la celda inicial de `Ejemplos_DN.ipynb` (y su `.html`) dicen lo
  mismo.
- `LEEME.md` separa las 39 pruebas de pytest de la verificación exhaustiva contra el
  oráculo.

### Comprobaciones

- `TesisLic` (170 páginas) y `TesisLic_sin_codigo` (126) compilan sin errores ni
  referencias indefinidas.
- Las 44 entradas de la bibliografía tienen su «Citado en…».
- Ninguno de los 46 teoremas, lemas, proposiciones, corolarios y definiciones queda partido
  entre dos páginas.
- Las 39 pruebas del programa pasan.
- `verificar_certificados.py` da los mismos resultados que en la v13.
- `det_entero` coincide con el determinante de numpy en 3 000 matrices enteras aleatorias.

### Pendiente

Sin cambios: la fecha de la portada, el logo del IICBA en alta resolución, la comparación con
Makuracki y Mróz, la variante de PDF/A y el DOI de Zenodo. Opcionales: renombrar `Kap0`…`Kap7`,
partir las líneas largas, redondear coordenadas TikZ, `historico/` y etiquetas de Git.

---

## V13: Cambios de la v13 respecto a la v12

Se corrigieron las referencias a la numeración vieja de la tesis (anterior a la v10) que
quedaban en el cuaderno `Ejemplos_DN.ipynb` y en el código:

| Archivo | Antes | Ahora |
| --- | --- | --- |
| `Ejemplos_DN.ipynb` | teorema 6.1 | teorema 3.2.2 |
| `Ejemplos_DN.ipynb` | algoritmo 6.1 | algoritmo 3.1 |
| `Ejemplos_DN.ipynb` | fig. 5.1 (título de una figura) | fig. 2.20 |
| `dn/__main__.py` | teorema 6.2 | teorema 3.2.2 |
| `dn/certificado.py` | algoritmo 6.1, teorema 6.2 | algoritmo 3.1, teorema 3.2.2 |
| `verificar_certificados.py` | algoritmo 6.1 | algoritmo 3.1 |
| `dn/generador.py` | Fig. 1.2 | figura 2.2 |
| `tests/test_dn.py` | observación 6.1 | observación 3.2.1 |

- `Ejemplos_DN.ipynb` se volvió a ejecutar y `Ejemplos_DN.html` se regeneró.
- Como el apéndice de la tesis incluye estos archivos, la tesis se recompiló:
  - las dos versiones compilan sin errores, con 168 y 124 páginas;
  - el PDF ya no contiene ninguna de las referencias viejas.
- Las 39 pruebas del programa pasan.

---

## V12: Cambios de la v12 respecto a la v11

La tesis no cambia; solo se agrega un cuaderno al programa.

### Cuaderno `programa_dn/Casos_representativos.ipynb`
- **Catálogo de 19 casos** agrupados por la respuesta correcta:
  - **tipo D** (8): los tres casos del teorema de pegado (polígono, espejo y espejo
    degenerado), G1 y G2 de la tesis, ciclos con punteadas, un espejo denso y un D9 al azar;
  - **positiva de otro tipo** (7): A7, el A-bloque F(4,3), un A8 al azar, E6, E7, el E8 de la
    tesis y un ciclo con cola que es E7;
  - **no positiva o no conexa** (4).
- **Tabla de resultados.** Para cada caso, la respuesta del algoritmo, la del oráculo y el
  certificado verificado. Los 19 casos coinciden con el oráculo y los 19 certificados se
  verifican.
- **Galería** de todos los casos en una figura.
- **Secciones por caso:**
  - los pasos del algoritmo en los tres casos del teorema;
  - las componentes triconexas;
  - los certificados escritos (matriz P, vector x con q(x) ≤ 0, determinante o
    componentes);
  - una animación de flaciones.
- **«Casos que engañan».** Bigráficas que parecen de tipo D y no lo son. Incluye un
  experimento que cuelga una arista en cada vértice de G1: en un vértice del núcleo ya no es
  de tipo D, y en una hoja da D11.
- **Comparación de cuatro métodos** con tiempos: el lineal, el cúbico, el de inflaciones (más
  el reconocimiento del diagrama que queda) y el oráculo. Coinciden en los 18 casos conexos.
- **Explorador interactivo** (ipywidgets). Se elige el caso o una bigráfica al azar con
  opciones de tipo, n, número de flaciones, semilla y perturbación, y la vista:
  - resultado;
  - pasos del algoritmo;
  - componentes triconexas;
  - certificado;
  - comparación de métodos.

  Su función se probó con 125 combinaciones de caso, vista y opciones, sin fallos.
- **Galería de bigráficas al azar** con opciones, y una celda para escribir bigráficas
  propias con el mismo formato que la línea de comandos.
- `Casos_representativos.html` es el cuaderno ya ejecutado, para verlo sin instalar nada.
- El README del programa enumera los dos archivos nuevos.

### Otros
- Los registros de cambios de todas las versiones están reunidos en este único `CAMBIOS.md`,
  igual que en el repositorio de GitHub.

---

## V11: Cambios de la v11 respecto a la v10

La tesis es para el grado de **Licenciado en Ciencias**. Se quitó todo lo que la presentaba
como tesis de maestría.

- **Nombres de archivo.** El sufijo «MSc» (Master of Science) se cambió por «Lic»:

  | Antes | Ahora |
  | --- | --- |
  | `TesisMSc.tex` y `TesisMSc.pdf` | `TesisLic.tex` y `TesisLic.pdf` |
  | `TesisMSc_sin_codigo.tex` y `.pdf` | `TesisLic_sin_codigo.tex` y `.pdf` |
  | `EncabezadoTesisMSc.tex` | `EncabezadoTesisLic.tex` |
  | `HojaTitulo/HojaTituloMSc.tex` | `HojaTitulo/HojaTituloLic.tex` |
  | `Tab_Simbolos/TabSimbolosMSc.tex` | `Tab_Simbolos/TabSimbolosLic.tex` |
  | `BibliMSC.bib` | `BibliLic.bib` |

  Las referencias a estos archivos en `LEEME.md` y en el `README.md` del programa también
  se actualizaron.
- **Metadatos del PDF.** El asunto dice ahora «Tesis de Licenciatura en Ciencias,
  Universidad Autónoma del Estado de Morelos».
- **Portada.** No cambia: ya decía «Para obtener el grado de LICENCIADO EN CIENCIAS».
  El texto de la tesis no mencionaba la maestría en ningún lugar.
- **GitHub.** El README del repositorio `tesis` decía «Tesis de maestría»; ahora dice
  «Tesis de licenciatura».
- Las dos versiones compilan sin errores: 168 páginas la completa y 124 sin código.

Los archivos `CAMBIOS*.md` anteriores se dejaron como estaban porque describen versiones
pasadas con los nombres de entonces. La carpeta de la plantilla original
(`Plantilla Tesis Maestría y Doctorado`) tampoco se tocó.

### Logo del IICBA

El logo que se subió el 23 de diciembre mide 172 × 78 píxeles, menos que el actual
`iicba.png` (269 × 110), así que se conservó el actual. Para cumplir los 300 ppp de la guía
a 1.6 cm de alto, el logo necesita al menos unos 190 píxeles de alto; lo ideal es un
archivo vectorial (PDF, SVG o EPS) pedido a la coordinación o a la página del IICBA.

---

## V10: Cambios de la v10 respecto a la v9

La v10 aplica el formato de la guía de la Facultad de Ciencias
(`Plantilla Tesis Maestría y Doctorado/Formato-de-tesis.pdf`). La versión completa tiene
168 páginas y la versión sin código, 124.

### Tipografía y página

- **Letra.** Arial 12 para el texto (fontspec). Si Arial no está instalada, se usa Liberation
  Sans, que tiene exactamente las mismas medidas; en Windows sale Arial. Las fórmulas
  conservan la letra matemática de LaTeX.
- **Interlineado.** Doble espacio. Las tablas, figuras, algoritmos, código, notas, índices y
  bibliografía van a espacio sencillo para que se lean bien, y las matrices se ajustaron
  para que no queden estiradas.
- **Márgenes.** 3 cm por todos lados, impresión por ambas caras.
- **Títulos.** Arial 13 en negritas: capítulos en mayúsculas («CAPÍTULO 3. METODOLOGÍA»),
  secciones en minúsculas y subsecciones en minúsculas cursivas. Se quitó el estilo
  decorativo de fncychap.
- **Paginación.** Romanos en las páginas preliminares y arábigos desde el capítulo 1, en
  la parte superior derecha de todas las páginas, incluida la primera de cada capítulo.
- **Nombres.** «Índice general», «Lista de siglas, símbolos y abreviaturas», «Lista de
  tablas», «Lista de figuras» y «Referencias», como en la guía.

### Portada

- Tiene los nueve datos de la guía con los tamaños indicados:
  - institución y área terminal (16);
  - título en mayúsculas (16);
  - TESIS (24) y «que presenta» (12);
  - autor en mayúsculas (18);
  - grado (16);
  - director y sinodales con su adscripción (16);
  - ciudad y fecha (14).
- El director aparece con su nombre completo, Dr. Antonio Daniel Rivera López (antes decía
  «Dr. Daniel Rivera López»).
- Los cuatro sinodales se tomaron del jurado revisor de la página siguiente.
- La fecha dice «DICIEMBRE DE 2026»; hay que cambiarla al mes y año de la presentación
  (está en `HojaTitulo/HojaTituloMSc.tex`).

### Estructura

Los capítulos se agruparon en la estructura de la guía sin reescribir su contenido:

| v10 | Contenido (v9) |
| --- | --- |
| 1. Introducción | Introducción. Ahora sigue el orden de la guía: planteamiento, hipótesis, justificación, objetivo general, objetivos particulares |
| 2. Fundamentación teórica | |
| 2.1 Antecedentes | 2.1.1 Formas cuadráticas y formas unitarias (cap. 2) y 2.1.2 Inflaciones y A-bloques (cap. 3) |
| 2.2 Marco teórico | 2.2.1 Componentes triconexas (cap. 4) y 2.2.2 Componentes triconexas en bigráficas de tipo Dn (cap. 5) |
| 3. Metodología | Algoritmo de reconocimiento (cap. 6) |
| 4. Resultados | Implementación y resultados (cap. 7) |
| 5. Conclusiones | Primera parte del cap. 8 |
| 6. Discusión | Segunda parte del cap. 8 |

- Para que la numeración siga siendo decimal y legible, los teoremas, lemas, definiciones y
  ecuaciones se numeran por sección (por ejemplo, Teorema 2.2.4).
- Las frases que decían «este capítulo» o «capítulo N» se corrigieron donde ahora se
  trata de una subsección, y la «Estructura de la tesis» describe la nueva organización.
- En el código, las referencias a la numeración de la tesis se actualizaron (Corolario
  2.1.23, Algoritmo 2.1, Lema 2.1.18, sección 2.2.2.2, figura 2.20, etc.).

### Figuras

- Las 22 figuras PNG de unos 96 ppp se redibujaron en TikZ, así que ahora son vectoriales
  y tienen resolución ilimitada. Están en `Figuras/tikz/`.
- Las posiciones de los vértices se tomaron de los PNG detectando los círculos con
  OpenCV. Las aristas se comprobaron así:
  - Figura del ensamble (𝔸₁₉): es definida positiva con determinante 20, como debe ser.
    Cada una de las 10 burbujas de la figura anterior es un A-bloque (determinante igual
    al número de vértices más uno).
  - Deshilado de F₄,₃: los seis pasos se calcularon aplicando las inflaciones del pie de
    figura, y el último da el camino x₁–x₂–…–x₇.
  - Árboles de búsqueda en profundidad: se copiaron arco por arco de las imágenes
    originales.
- `plotgraph.png` ya cumplía (unos 470 ppp efectivos), y las figuras `A-bloque*.pdf` ya
  eran vectoriales.
- Tres figuras sin pie que estaban como flotantes se pusieron centradas en su lugar, porque
  con el doble espacio partían párrafos.

### Resumen

- Se reescribió con 188 palabras (la guía pide de 150 a 200). Contesta qué se hizo, por
  qué, cómo, qué se aprendió y por qué importa.
- El abstract se ajustó igual (183 palabras).

### Otras correcciones

- En la bibliografía, Roussopoulos 1973 y Lehot 1974 estaban repetidos. Se dejó una sola
  entrada de cada uno, con su DOI.
- La tabla de raíces positivas de la subsección 2.1.2 quedó centrada; antes estaba metida
  en el párrafo.

### Comprobaciones

- Las dos versiones compilan sin errores ni referencias indefinidas.
- Las 44 entradas de la bibliografía tienen su «Citado en…».
- Ninguno de los 46 teoremas, lemas, proposiciones, corolarios y definiciones queda
  partido entre dos páginas.
- Las 39 pruebas del programa pasan.

### Pendiente

- Mes y año de la portada.
- El logo del IICBA (`iicba.png`) sale a unos 175 ppp en la portada. Si hay una versión de
  mayor resolución, conviene sustituirla.
- La comparación con Makuracki–Mróz, cuando se tenga el artículo.
- La guía habla de «Licenciado en Ciencias». La portada ya lo decía así, pero conviene
  confirmar el grado y el área terminal con la coordinación.

---

## V9: Cambios de la v9 respecto a la v8

- **Figura 3.8 en TikZ.** Las cuatro subfiguras del ejemplo de fusión de dos A-bloques
  (`graph14.png` a `graph17.png`, de unos 125–130 ppp) se redibujaron como TikZ vectorial
  en `Kap2/Kap2.tex`, con la misma disposición de los vértices. Los PNG se borraron de
  `Figuras/` porque ya no se usan.
- **Comprobación.** Antes de dibujarlas se verificaron las aristas con matrices: aplicar
  T₂₃⁻ a la gráfica original da (b), T₃₂⁺ da (c) y T₂₁⁺ da (d), que es el A-bloque F₄,₂.
  Las cuatro coinciden con las imágenes originales, así que el contenido de la figura no
  cambió.
- En el código, cuatro referencias a la numeración vieja de la tesis se actualizaron (Corolario
  2.13 → 3.14, Algoritmo 2.1 → 3.1, Lema 2.8 → 3.9) en `README.md`, `dn/__init__.py`,
  `dn/inflaciones.py` y `dn/clasificador.py`.
- Las dos versiones compilan sin errores: 121 páginas la completa y 86 sin código, con las
  42 referencias de regreso de la bibliografía.

### Pendiente

- Comparación con el algoritmo de Makuracki–Mróz (Math. Comp. 90 (2021) 389–412). El texto
  completo no es de acceso abierto; se agregará cuando se tenga el artículo.
- Subida a GitHub: la tesis va en `ackermanl77/tesis` (carpeta `Tesis corregida v9/`) y el
  programa en `ackermanl77/program_Dn`, con la integración continua ya en
  `.github/workflows/pruebas.yml`.

---

## V8: Cambios de la v8 respecto a la v7

La v8 aplica las sugerencias del documento «Sugerencias de mejora de la tesis (v7)». La
versión completa pasó de 111 a 121 páginas, en buena parte por el código nuevo del apéndice.
La versión sin código pasó de 84 a 86.

### Matemáticas

- **Reorganización de los capítulos 3 y 5.** La caracterización del tipo A por vectores se
  movió a una sección nueva al final del capítulo 3: «3.3 El tipo A mediante vectores». Esa
  sección contiene los lemas de representación, árboles y vértices de corte, y la prueba
  completa del corolario 3.14 (antes 3.15).
  - La argumentación con inflaciones del lema 3.11 y del teorema 3.13 se conserva, pero el
    texto dice que es la idea de la demostración y remite a la sección 3.3.
  - La sección 5.2 ahora contiene solo la parte con un ciclo (tipo D) y cita los lemas del
    capítulo 3.
- **Finitud de las raíces.** La reducción de Lagrange y la cota coordenada por coordenada
  (antes lemas 3.3 y 3.4, con el ejemplo 4) se sustituyeron por una prueba de cuatro líneas:
  una forma positiva cumple q(x) ≥ λ‖x‖², así que sus raíces están en una bola. Por eso la
  numeración del capítulo 3 bajó en uno.
- **Ejemplo resuelto en la sección 5.2.** Para G₂ se dan los vectores w₁, …, w₆, la gráfica
  signada Γ (nueva figura 5.2), las particiones de los A-bloques, los σᵢ y el cálculo
  ⟨w₃, w₄⟩ = 0.
- **Relación con la literatura (sección 5.2).** Un párrafo nuevo dice qué es conocido (la
  representación en D∞: Chawathe–Vijayakumar, Greaves et al.; las gráficas bidirigidas de
  Jiménez González–Mróz) y qué aporta la tesis: una demostración elemental del teorema de
  pegado en el lenguaje de bigráficas.
- **Relación con el tipo E (sección 5.2).** Con n > 8, una bigráfica conexa es positiva si y
  solo si es la bigráfica de línea de un árbol o de una gráfica con un ciclo desbalanceado.
  Esto explica la observación de la sección 6.4.

### Código (`programa_dn`, versión 1.1.0)

- **Certificados (`dn/certificado.py`, sección 7.4 nueva).**
  - Respuesta positiva: matriz entera P con det P = ±1 y Pᵀ A_Dn P = A_G. Se construye con
    la demostración de la sección 5.2.
  - Respuesta negativa: un vector x ≠ 0 con q(x) ≤ 0, el determinante (positiva con
    det ≠ 4) o las componentes conexas.
  - Todo certificado se verifica con aritmética entera.
- **Tercer oráculo (`verificar_certificados.py`).**
  - Se comprobaron los certificados de los 197 344 representantes con n = 4…7. Todos se
    verifican, y los positivos son exactamente los 3, 11, 29 y 70 de tipo D.
  - El resultado está en `resultados/certificados.txt` y en `resultados/verificacion.txt`,
    que se regeneró completo: 39 pruebas, 0 discrepancias en todas las comprobaciones.
- **Línea de comandos.** `python -m dn archivo.txt --certificado`, con el ejemplo
  `ejemplos/G2.txt`.
- **Pruebas.** Hay 4 pruebas nuevas, 39 en total. La CI corre `pytest --cov` (cobertura
  global del 67 %; 97 % en `certificado.py` y 98 % en `clasificador.py`) y
  `verificar_certificados.py 6`.
- **Versiones.** `requirements.lock` fija las versiones exactas usadas.
- **Apéndice.** El apéndice de código incluye `certificado.py`, `__main__.py` y
  `verificar_certificados.py`.

### Estructura y redacción

- La introducción tiene una sección nueva, «Aportaciones», con cuatro puntos. La sección
  «Estructura de la tesis» se actualizó.
- Las conclusiones agregan dos resultados: la demostración nueva y los certificados.
- En «Trabajo futuro» se cambió la construcción de la matriz P, que ya se hizo, por un
  segundo algoritmo que reconstruya Γ con el reconocimiento lineal de gráficas de línea
  (Roussopoulos 1973; Lehot 1974; se agregaron a la bibliografía con DOI verificado).
- **Notación.** Todos los vectores se escriben en negritas (215 sustituciones de
  `\overrightarrow`), y E^d_sr se escribe con **e**. La tabla de símbolos agrega A_G, ⟨·,·⟩,
  E^d_sr, S(q), R(q), rad(q), (Γ, **w**), L(Γ, **w**), σᵢ, Λ_A, Λ_D y Δ̃.

### Formato

- **Abstract.** Resumen en inglés con palabras clave (página nueva después del Resumen) y
  palabras clave en el Resumen en español. Se cargó el inglés con `\babelprovide` para la
  separación silábica.
- **Metadatos del PDF.** Título, autor, tema, palabras clave e idioma (es-MX).
- **Bibliografía.**
  - Harary ahora tiene editorial, ciudad e ISBN en lugar del enlace a Google Books.
  - Se agregaron los DOI verificados de Tarjan 1974, Pérez–Rivera 2018, Di Battista–Tamassia
    1996, Cameron et al. 1976 y Gavrilyuk et al. 2021, y el arXiv de Greaves et al. 2015.
  - Las demás entradas sin DOI son de revistas o años que no lo tienen (Bol. Soc. Mat.
    Mexicana, Expositiones Math. 1999, etc.) o no se pudieron verificar.
- **Referencias de regreso.** Se corrigió un efecto de `\babelprovide` que las ocultaba. Se
  revisó que «Citado en la página 1/8» corresponde a citas de la introducción (capítulo 1),
  no a las páginas preliminares; era correcto.

### Sugerencias que no se aplicaron (y por qué)

- **PDF/A.** Requiere un validador (veraPDF) y conocer la variante que pide el repositorio
  de la UAEM. La plantilla ya carga `hyperxmp`, así que el siguiente paso es corto cuando
  se sepa la variante.
- **Código con DOI (GitHub + Zenodo).** Necesita tu cuenta. El README y la CI ya están
  listos para subirse.
- **Comparación con Makuracki–Mróz.** Implementar su algoritmo O(n²) de manera fiel es un
  trabajo aparte; quedó pendiente.
- **Figuras PNG.** Se revisó la resolución efectiva: entre 125 y 360 ppp. Las más bajas son
  graph14–graph17, de unos 125–130 ppp, y conviene redibujarlas en TikZ. La figura 4.1 no
  tiene aristas que se crucen; esa observación del documento de sugerencias era incorrecta.
- **Diapositivas y preparación de la defensa, revisión del Dr. Rivera, hoja de firmas.**
  Quedan fuera de esta versión de la tesis.

---

## V7: Cambios de la v7 respecto a la v6

La v7 solo cambia la navegación dentro del PDF. El contenido matemático, el texto y la
paginación son los de la v6: 111 páginas la versión completa y 84 la versión sin código.

- **Colores de los enlaces.**
  - Antes, las referencias internas (teoremas, lemas, figuras, secciones) estaban en negro y
    no se notaba que eran enlaces.
  - Ahora van en azul oscuro y las citas bibliográficas en verde oscuro.
  - El índice, la lista de tablas y la lista de figuras siguen en negro, aunque también son
    enlaces.
- **Frase completa como enlace.** En 179 lugares, ahora se puede hacer clic en toda la frase
  («teorema 2.6», «figura 3.4», «sección 5.2», «algoritmo 6.1», etc.) y no solo en el número.
  Las referencias dentro de los pies de figura conservan su forma anterior, porque esos textos
  se copian a la lista de figuras.
- **Referencias de regreso en la bibliografía.** Cada entrada termina con «Citado en las
  páginas …». Esos números también son enlaces, así que se puede ir de una referencia a los
  lugares donde se usa.
- **Bibliografía.** La URL de SageMath ya no lleva el ancla `#...`, que no funcionaba con las
  referencias de regreso. La página a la que lleva es la misma.

Para volver al punto de lectura después de seguir un enlace se usa el botón «atrás» del
visor de PDF: Alt + ← en Adobe Acrobat y en la mayoría de los navegadores.

Archivos modificados: `EncabezadoTesisMSc.tex`, `TesisMSc.tex`, `BibliMSC.bib`, los
capítulos `Kap0`–`Kap7`, `Anexos.tex` y los dos PDF.

---

## V6: Cambios de la v6 respecto a la v5

La v6 aplica las correcciones del documento «Revisión matemática de enunciados y pruebas (v5)»
y agrega una demostración completa del teorema 5.1 (pegado de D-núcleo de Abarca y Rivera), que
antes solo se citaba. El código (`programa_dn`) no cambió. La versión completa pasó de 103 a
111 páginas y la versión sin código de 76 a 84; el aumento viene casi todo de la nueva
sección 5.2.

Los números de teoremas y lemas que se citan aquí son los de la v6. En los capítulos 3 y 5 la
numeración se recorre porque se agregaron lemas.

### Nueva sección 5.2: demostración del teorema 5.1

La demostración es propia y no sigue la de [1]. Cada vértice de la bigráfica se representa por un
vector ±e_a ± e_b de ℤⁿ, de modo que la bigráfica es la «bigráfica de línea» de una gráfica
signada auxiliar Γ.

- Lemas 5.2 y 5.3: los vectores de norma 2 de ℤᴺ son ±e_a ± e_b, y la matriz de Gram de esos
  vectores es la matriz de la bigráfica de línea.
- Lema 5.4: una bigráfica conexa es de tipo A_m si y solo si es la bigráfica de línea de un árbol.
- Lema 5.5: describe los vértices de corte de esa bigráfica.
- Corolario 5.6: da una demostración completa e independiente del corolario 3.15 (antes 3.13),
  cuya prueba en el capítulo 3 era un esbozo.
- Lema 5.7: calcula el determinante de una gráfica signada con un solo ciclo. Vale ±2 o 0 según
  la paridad del ciclo.
- Lema 5.8: las raíces simples de D_n forman una base de la red {x ∈ ℤⁿ : Σxᵢ par}.
- Prueba del teorema 5.1 en las dos direcciones.
  - (⇒) La matriz de G se escribe como WᵀW, Γ resulta conexa con n vértices y n aristas, y su
    ciclo da el D-núcleo.
  - (⇐) Se pegan los árboles de las Fᵢ para formar Γ, y el determinante ±2 da la
    Z-equivalencia con D_n.

El teorema 5.1 ahora pide que G sea conexa. Esa hipótesis ya estaba implícita y es la que usa
el teorema 6.2. Antes de escribir la demostración se comprobó la estrategia con 3 000 gráficas
aleatorias. En todas, la bigráfica de línea de una gráfica con un ciclo resultó de tipo D_n
exactamente cuando el ciclo es desbalanceado, y la de un árbol resultó siempre de tipo A.

### Correcciones de prioridad 1: enunciados y pruebas incorrectos

- **Lema 2.8:** la prueba usa e_i − e_j cuando q_ij ⩾ 2 y e_i + e_j cuando q_ij ⩽ −2, con los
  valores 2 ∓ q_ij correctos.
- **Lema 2.7, caso árbol:** se reescribió con las longitudes (p, q, r) de los brazos del vértice
  de grado 3. Se eliminaron «Bn» y «n > 8», el detalle que se había dejado para el Dr. Rivera
  en la v5.
- **Ejemplo 3:** el vector radical es z = (1, 2, 3, 2, 1, 2, 1) y se escribe «k ⩾ 8».
- **Teorema 2.5:** ahora dice «entradas positivas en la diagonal».
- **Definición de E^d_sr y ecuación (3.1):** se fijó una sola convención, la que usan los
  ejemplos. La sustitución es x_s ↦ x_s + d x_r, cambian solo el renglón y la columna r, y la
  condición de forma unitaria es c_rr = 2. Los pasos de reconexión se redactaron de nuevo con
  r y s.
- **Lema 3.1:** se agregó la hipótesis d ≠ 0.
- **Lema 3.3 y reducción de Lagrange:**
  - El lema 3.3 ahora se enuncia para formas definidas positivas, con el contraejemplo
    q = x₁x₂ para el caso general.
  - En la reducción de Lagrange se factoriza solo x_k: ya no se divide entre q_kℓ, que podía
    valer 0.
- **Lema 3.8 (antes 3.6):**
  - Ahora vale para n ⩾ 4 y se aclara que C(3) = F₂,₁ sí es de tipo A₃.
  - Se definió E_i (el cambio x_i ↦ −x_i) y se agregó el argumento de paridad.
- **Lema 3.11 (antes 3.9):**
  - El deshilado produce un camino A_{m+m′}, no F_{m,m′}.
  - Se corrigió el subíndice F_{m,m}.

### Correcciones de prioridad 2: huecos de argumentación

- **Teorema 2.6:** se agregaron dos lemas al final de la sección 3.1.
  - Lema 3.5: la Z-equivalencia conserva la conexidad de una forma positiva. La prueba usa
    raíces.
  - Lema 3.6: el tipo Dynkin es único. Se calculan los determinantes con la recurrencia de las
    hojas.
  - En el capítulo 2 se definió «forma unitaria conexa». También se agregó que la dirección ⇐
    se sigue de los lemas 2.3 y 2.7.
- **Lema 2.7:**
  - Se agregó el paso que faltaba: si G contiene un diagrama euclidiano, q_G(z) ⩽ 0 para el
    vector radical extendido con ceros.
  - El radical ahora se define como el núcleo de A.
- **Algoritmo 3.1:** se justificó la cota t. Hay a lo más |R⁺(q_Δ)| − m iteraciones.
- **Lema 3.9 (antes 3.7):**
  - Se separaron los casos «x e y adyacentes» y «x e y no adyacentes».
  - Se corrigió la figura del caso adyacente: dibujaba la arista z–w en lugar de x–w.
  - Se aclaró que puede haber más de dos componentes.
  - Se agregó la verificación de los 2⁵ estilos.
- **Teorema 3.14 (antes 3.12), dirección ⇒:**
  - La inducción ahora se hace sobre D_i.
  - La conclusión ℓ = 2 se apoya en la unicidad del tipo (lema 3.6).
  - Una nota después del corolario 3.15 dice que las pruebas del capítulo 3 siguen a [6] y
    remite a la prueba completa del corolario 5.6.

### Correcciones de prioridad 3 y menores

- **Capítulo 2:**
  - Ejemplo 2: se quitó «= Pᵀ».
  - Lista antes del lema 2.7: dice «aristas punteadas».
  - Teorema 2.2: se aclaró que P es ortogonal.
  - Se agregó la convención de que «positiva» significa «definida positiva».
- **Capítulo 3, recorrido del algoritmo 3.1:**
  - Ahora dice −x₂x₄ en lugar de −x₃x₄. Las figuras ya estaban bien.
  - La conclusión nombra el camino 3–1–2–4.
- **Capítulo 3, otros:**
  - Ensamble: la referencia ahora apunta a la figura 3.4.
  - El teorema 3.7 (antes 3.5) se declara citado sin demostración.
  - Lema 3.4: se corrigieron las barras de valor absoluto y se aclaró la inducción descendente.
  - Terminación: la prueba usa T⁺(z) = e_s en lugar de z.
  - Definición de k-conexa: ahora pide al menos k+1 vértices.
  - Lema 3.10 (antes 3.8): una línea sobre la completitud.
- **Capítulo 4:**
  - La definición 4.2 se reformuló como en Hopcroft–Tarjan.
  - En el ejemplo se agregaron los pares {1,3} y {4,8} (siete en total).
- **Capítulo 5:**
  - Definición 5.3: se aclaró el caso h = 2.
  - Regla de estilos sin arista real: se redactó de nuevo.
  - Ejemplo G₁,₁: se agregó el par {2,4}.
- **Capítulo 6:**
  - Definición 6.2: dice cuál copia recibe cuál estilo.
  - Definición 6.3(b): se aclaró el caso K₁ triángulo.
  - Observación 6.1: se agregó la equivalencia de paridad.
  - Teorema 6.2: el subcaso de dos triángulos se concluye explícitamente.
  - Se unificó la cota de EsABloque.
- **Capítulo 7:** se nombraron los 337 casos aleatorios que faltaban: son bigráficas no conexas.
  El dato se tomó de `resultados/verificacion.txt`.
- **Capítulo 8 y resumen:** mencionan la nueva demostración. Se quitó «se cita sin demostración».

### Verificación

- Las dos versiones compilan con LuaLaTeX sin errores, sin caracteres faltantes y sin
  referencias sin resolver.
- Se revisaron visualmente las páginas nuevas y la paginación. Los enunciados siguen
  protegidos contra cortes de página.

---

## V5: Cambios de la v5 respecto a la v4

La v5 aplica la revisión ortográfica de la v4 (documento «Revisión ortográfica de la tesis (v4)»).
Solo se tocaron los archivos `tesis/Kap1` a `tesis/Kap5`. El contenido matemático, el código
y la paginación se dejaron igual. Las páginas son las mismas: 103 en la versión completa y
76 en la versión sin código.

### Qué se aplicó

**Capítulo 2 (`Kap1.tex`)**
- Se corrigieron «Bigrafica» → «Bigráfica» en un pie de figura y «para toda i≠k» → «para todo i≠k».
- Se agregó el punto final que faltaba en los teoremas 2.1, 2.4 y 2.6, en un elemento de lista,
  en los casos de la demostración final y en la última frase del capítulo.
- Antes, una fórmula completa ocupaba el lugar de «un vértice x» (sección de bigráficas).
  Ahora el texto dice: «la existencia de un vértice x nos dice que la forma cuadrática está
  definida sobre una variable x».
- Hubo ajustes de puntuación: comas en incisos y después de «Para comenzar», «Más aún» y
  «por lo tanto»; punto y coma antes de «luego» y «por lo tanto». También se quitaron espacios
  antes de comas y puntos.
- Algunos cambios de redacción menores: «se sigue el siguiente» → «se obtiene el siguiente»;
  «por teorema anterior» → «por el teorema anterior»; «todos … son todos» → «son»;
  «A4, por lo tanto es el tipo» → «A4; por lo tanto, A4 es el tipo».
- Se completó «será demostrada en \ref{…}» → «se demostrará en la sección \ref{…}.».
- La definición de vectores radicales y del radical rad(q) quedó en frases separadas.
- La frase «q_Δ(x1,…,x4) donde x1 = … = 1» ahora dice «= 0 cuando x1 = … = 1».

**Capítulo 3 (`Kap2.tex`)**
- Se corrigieron «arista solida» → «sólida», «Como se construye» → «Cómo se construye» y
  «se hace los siguiente» → «se hace lo siguiente». También «q(x_k,…,x_k)» → «q(x_k,…,x_n)».
- Se cerró el paréntesis que faltaba en «(con a_rr = a_ss = 2 y a_rs = a_sr)».
- Dos referencias estaban escritas a mano y apuntaban mal: «figura 2.5» y «lema 2.9». Ahora
  usan `\ref` y muestran 3.5 y 3.9.
- Se quitaron los asteriscos sueltos «(*)» y «*».
- «grafo» → «gráfica» (3 veces), para mantener la terminología del resto del texto.
- Otros cambios: «converso» → «recíproco»; «consiste de» → «consiste en»; «Con base al» →
  «Con base en el»; «contradecimos» → «contradiríamos»; «les llamaremos» → «las llamaremos»;
  «(ver Corolario …)» → «(véase el corolario …)»; «por lema/teorema» → «por el lema/teorema».
- Hubo comas y puntos y coma en oraciones largas, y se partió en dos la frase de la tabla de
  raíces positivas. Las citas dobles se unieron en `\citep{a,b}` y se ajustaron los pies de
  figura.

**Capítulos 4 a 6 (`Kap3.tex`, `Kap4.tex`, `Kap5.tex`)**
- Los pares de separación ahora se escriben como conjuntos {3, 4}, no como (3, 4). Esto se
  aplicó en el pie de la figura 4.1 y en el ejemplo del capítulo 5.
- En el pseudocódigo del algoritmo 4.1 se cambió «and/or» → «y/o».
- Las frases «búsqueda primero en profundidad» y «recorrido primero en profundidad» ahora
  dicen «búsqueda en profundidad». Se cambió «Los caminos generados de» → «… en».
- Se agregó la coma en «A lo largo del capítulo, G es…».

**Patrones recurrentes**
- Se puso coma antes de «entonces» en 21 condicionales «Si …, entonces» (capítulos 2, 3 y 6).
- Se puso coma después de «Por lo tanto» cuando abre la oración principal, en 7 casos más.
- «si, y solo si,» → «si y solo si» (1 caso).
- Todos los pies de figura con frase completa terminan en punto. Los subpies cortos, como
  «Original», «F_{3,0}» o «T_{67}^-», se dejaron sin punto.

### Qué NO se cambió, a propósito

Estos dos detalles son matemáticos, no ortográficos. Conviene que los revise el Dr. Rivera:

1. **`Kap1.tex`, línea 753:** dice «z_k = 0 para todo z_k ⩾ 8». Lo más probable es que deba
   decir «para todo k ⩾ 8». Se dejó tal cual. Solo se quitó el espacio antes de la coma en
   «z6 = 6 , z7».
2. **`Kap1.tex`, línea 885 (parte de E7/E8):** dice «Si tenemos que G ≠ E7 entonces n > 8».
   Quizá deba decir n > 7. Esa oración se dejó intacta, sin la coma del patrón «Si …, entonces»,
   para no tocarla. La oración anterior de esa línea sí se corrigió («Como habíamos supuesto
   que G ≠ E6, se tiene n > 6.»).

Estos tres casos dudosos también se dejaron como estaban:
- «disconexa»: se usa en teoría de gráficas, aunque la RAE prefiere «inconexa».
- «Este tipo de polinomios surgen»: la concordancia en plural es aceptable.
- «acostumbramos a escribir»: tanto «acostumbrar a» como «acostumbrar» son correctos.

### Verificación

- Las dos versiones se compilaron con LuaLaTeX, sin errores, sin caracteres faltantes y sin
  referencias sin resolver.
- Se revisó otra vez la paginación. No hay páginas vacías ni enunciados partidos entre páginas.

---

## V4: Cambios de la versión 4 (respecto a `Tesis corregida v3`)

Esta versión aplica únicamente **correcciones ortográficas y de puntuación**. No se
modificó el contenido matemático, la estructura, la bibliografía ni el código. Los archivos
afectados son `tesis/Kap1/Kap1.tex`, `tesis/Kap2/Kap2.tex`, `tesis/Kap4/Kap4.tex`,
`tesis/Kap5/Kap5.tex` y `tesis/EncabezadoTesisMSc.tex` (un comentario).

### 1. Tildes (acentos)

- «veremos **como** pasar» → «veremos **cómo** pasar» (Kap1).
- «Por lo **cuál**» → «Por lo **cual**» (Kap1).
- «Como se **vera**» → «Como se **verá**» (Kap1).
- «decidir **cuando** una matriz» → «decidir **cuándo** una matriz» (Kap1).
- «aristas **solidas**» → «aristas **sólidas**» (Kap1, tres veces; Kap2, una vez).
- «**Aun** no hemos» → «**Aún** no hemos» (Kap1).
- «se dará **termino**» → «se dará **término**» (Kap1).
- «Veamos **como** funciona» → «Veamos **cómo** funciona» (Kap2).
- «De **aqui** concluimos» → «De **aquí** concluimos» (Kap2).
- «**pseudocodigo**» → «**pseudocódigo**» (Kap2).

### 2. Homófonos y palabras

- «**por que** son de tipo» → «**porque** son de tipo» (Kap2).
- «**por que** si este fuera el caso» → «**porque** si este fuera el caso» (Kap2).
- «¿Qué efecto tiene T… **si** sobre una forma?» → se eliminó el «si» sobrante (Kap2).

### 3. Concordancia de género y número

- «algunos **curso** básicos» → «algunos **cursos** básicos» (Kap1).
- «radica en que **permite** dar» → «radica en que **permiten** dar» (Kap1).
- «**a el** grafo circular» → «**al** grafo circular» (Kap2).
- «gráficas **biconexa ($2$-conexos)**» → «gráficas **biconexas ($2$-conexas)**» (Kap2).
- «dos componentes **conexos**» → «dos componentes **conexas**» (Kap2).
- «otra **subgrafo biconexo**» → «otra **subgráfica biconexa**» (Kap2).
- «componentes **biconexos**» → «componentes **biconexas**» (Kap2).
- «al quitarlos la **deja** desconectada» → «al quitarlos la **dejan** desconectada» (Kap2).
- «cada Kᵢ es **biconexo**» → «cada Kᵢ es **biconexa**» (Kap5).

### 4. Mayúsculas y minúsculas

- «codificada en G: **La** existencia» → «…: **la** existencia» (Kap1).
- «muy sencilla: **Se** parte» → «…: **se** parte» (Kap2).
- «**Euclidiano**/**Euclidiana**» → «**euclidiano**/**euclidiana**» (adjetivo, Kap1, cuatro veces).
- «diagramas **Extendidos**» y «diagrama de Dynkin **Extendido**» → «**extendidos**»/«**extendido**» (Kap1, tres veces).

### 5. Guion y unión de palabras

- «**Bi-gráficas** asociadas» → «**Bigráficas** asociadas» (sin guion, Kap1).
- «**sub-bigráfica**» → «**subbigráfica**» (sin guion, Kap1).

### 6. Puntuación y espaciado

- «por lo que␣␣para abreviar» → un solo espacio (Kap1).
- «entonces n > 8**.,** de donde» → «entonces n > 8**,** de donde» (Kap1).
- «una forma unitaria q**?.**» → «una forma unitaria q**?**» (Kap2).
- «de Dynkin**(**figura» → «de Dynkin **(**figura» (Kap2).
- «la matriz es simétrica**.** Podemos interpretar» → «…simétrica**,** podemos interpretar» (Kap2).
- «el intervalo [−σᵢ**],** σᵢ]» → «el intervalo [−σᵢ**,** σᵢ]» (corchete, Kap2).
- «que inicia en x**,** pasa solamente» → se añadió la coma (Kap2).
- «no triconexa**(**3-conexa)» → «no triconexa **(**3-conexa)» (Kap2).
- «la arista z–w**(**en otro caso» → «la arista z–w **(**en otro caso» (Kap2).
- «de una gráfica**,** es una subgráfica» → se quitó la coma (Kap2).

### 7. Norma vigente (OLE 2010)

- «**sólo**» → «**solo**» (sin tilde, en todo el documento; la tesis ya usaba «solo» en el resto).
- «grado menor **a** 3» → «grado menor **que** 3» (Kap1).

### 8. Ajustes menores de estilo (no ortográficos)

- «**los cuales** son …» → «**que** son …» (Kap4).
- «**el cual** es …» → «**que** es …» (Kap4).

### Pendiente (no se modificó)

- `Kap1` (§1, radicales): la oración «…sabemos que q_Δ(x₁,x₂,x₃,x₄) donde x₁=x₂=x₃=x₄=1»
  queda incompleta; conviene completarla, por ejemplo «…sabemos que q_Δ(x₁,x₂,x₃,x₄) = 0
  cuando x₁ = x₂ = x₃ = x₄ = 1». Se dejó sin tocar para no alterar el contenido.

### Verificación

- Los dos PDF (`TesisMSc.pdf`, 103 páginas, y `TesisMSc_sin_codigo.pdf`, 76 páginas) se
  recompilaron con la secuencia `lualatex → bibtex → lualatex → lualatex` en MiKTeX, sin
  errores ni caracteres faltantes. Nota: `latexmk` no se usó porque requiere Perl, que no
  está instalado; la secuencia manual produce el mismo resultado.

---

## V3: Cambios de la versión 3 (respecto a `Tesis corregida v2`)

Para cada punto se indica primero si aplica a esta tesis.

### 1. Estilo de citas — aplicaba

`natbib` estaba en modo numérico (`numbers`), pero `apalike` es un estilo autor-año: en el
texto aparecían números ([28]) y la bibliografía salía sin números, con formato
"Autor (año)", de modo que no había forma de encontrar la referencia [28].

- Se cambió `\bibliographystyle{apalike}` por `plainnat`: es numérico, compatible con
  natbib, ordena alfabéticamente y muestra el DOI. Ahora la lista está numerada [1]–[44].
- Se eligió el estilo numérico y no el autor-año porque el texto ya nombra a los autores
  antes de cada cita ("Pérez, Abarca y Rivera [28]"); con autor-año los nombres saldrían dos veces.
- De paso: "AUSLANDER and PARTER" → "Auslander and Parter" y la edición del libro de Lay.

### 2. `verificacion.txt` desactualizado — aplicaba

Decía "31 passed" y solo tenía las pruebas de la v1. Se regeneró completo con el nuevo
`verificar_todo.sh`: entorno (versiones), 35 pruebas de pytest, exhaustivo n = 4 y 5,
aleatorias (20 000 y 30 000), exhaustivo módulo conmutación n = 6 y 7, y 10 000 negativos
difíciles. Todo con 0 discrepancias, también después de los cambios al clasificador.

### 3. Referencias nuevas — las tres aplican; se verificaron en línea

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

### 4. Código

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

### 5. Paginación (lectura más fluida)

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

### 6. Versión sin código fuente

- `tesis/TesisMSc_sin_codigo.tex` → `tesis/TesisMSc_sin_codigo.pdf` (76 páginas). Es la
  misma tesis sin el apéndice A. No es una copia: solo define `\sincodigo` y carga
  `TesisMSc.tex`, así que cualquier corrección futura al texto aparece en las dos versiones.
- Las dos frases que remitían al apéndice (en la Introducción y al inicio del capítulo 7)
  dicen en esta versión que el código se entrega en formato electrónico junto con la tesis.
- Se compila igual: `latexmk -lualatex TesisMSc_sin_codigo.tex`.

### Verificación

- La tesis compila sin errores ni caracteres faltantes: 103 páginas (76 sin el código).
- 35 pruebas de pytest pasan; `resultados/verificacion.txt` está regenerado.

---

## V2: Cambios de la versión 2 (respecto a `Tesis corregida`, v1)

Se aplicaron las ocho recomendaciones de la segunda revisión. La número 5 (experimentos)
se hizo después, en una segunda etapa; está al final de este archivo. Los números de capítulo son los del PDF.

### Recomendación 1 — Complejidad del método de inflaciones

- **Resumen, Introducción (cap. 1) y §6.4:** se eliminó la afirmación de que no se sabe si
  el método de inflaciones es polinomial. Ahora se dice que su implementación directa hace
  O(n⁶) operaciones (Pérez, Abarca y Rivera, 2018) y que hay cotas polinomiales para
  variantes del método en formas no negativas (Zając, 2020; Makuracki y Mróz, 2019).
- **Bibliografía:** entradas nuevas `Zajac2020` (Discrete Appl. Math. 283, 28–43) y
  `MakurackiMroz2019` (Linear Algebra Appl. 580, 128–165).
- **Corrección a la segunda revisión:** allí se atribuyó el artículo de Discrete Applied
  Mathematics de 2020 sobre el algoritmo de inflaciones polinomial a Simson; su autora es
  Katarzyna Zając. La tesis cita a la autora correcta.

### Recomendación 2 — Matiz sobre la complejidad lineal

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

### Recomendación 3 — Trabajos relacionados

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

### Recomendación 4 — Rigor en la demostración

- **Lema 6.1 nuevo:** describe los pares de separación del marco Φ(B) (solo los pares
  {xᵢ, xᵢ₊₁} con |V(Kᵢ)| ≥ 3 y los pares no consecutivos de H) y, de ahí, el árbol SPQR.
  La demostración del teorema 6.2 ahora lo cita en lugar de afirmarlo.
- **Observación 6.1 nueva:** el caso h = 2 y el caso del 4-ciclo, en el que el árbol SPQR
  es un solo polígono y los núcleos espejo se revisan aparte.
- **Proposición 6.3:** el argumento de costo de EsABloque coincide ahora con el código:
  cada comprobación exitosa consume una arista distinta, así que cuesta O(k + m_B).

### Recomendación 6 — Capítulo de Hopcroft y Tarjan

- **Cap. 4 reescrito** (de 1 213 a unas 720 líneas de fuente, 9 páginas menos): resumen
  propio de pares de separación, componentes, árbol SPQR, búsqueda en profundidad, lowpt,
  orden φ y búsqueda de caminos, con remisión a Hopcroft–Tarjan y Gutwenger–Mutzel para
  las demostraciones.
- Se conservan todas las figuras y ejemplos propios (gráfica de 13 vértices, componentes de
  separación, árbol de recorrido, tabla lowpt, orden φ, caminos, componentes finales),
  y las etiquetas que se usan en otros capítulos (`cap:triconexas`, `lema:3.2`).
- Se comprobó con `dn/hopcroft_tarjan.py` que la tabla lowpt, el orden φ y los caminos
  del ejemplo coinciden con el programa.

### Recomendación 7 — Ortografía y redacción

- Correcciones en los cap. 3, 5, 7 y 8: sólida, algún, más, "del" en lugar de "de el",
  subgráfica biconexa, "Esto es", "vértice" en las tablas, "las componentes", comillas y
  guiones tipográficos (que no se veían en la fuente de la tesis). Las erratas del cap. 4
  original desaparecieron con la reescritura.
- **Observación 5.1:** "Una versión anterior de este trabajo…" → "Una regla natural, pero
  incorrecta, sería…". Se quitaron también las referencias a versiones previas en los
  cap. 7 y 8.

### Recomendación 8 — Licencia, versiones y referencias

- `programa_dn/LICENSE` (GPL-3.0-or-later) y sección "Licencia" en el README; el Apéndice A
  lo menciona. Se eligió GPL porque el código importa passagemath-graphs (GPL-2.0-or-later).
  **El autor puede cambiar la licencia si lo prefiere,** siempre que sea compatible.
- `requirements.txt` fija `passagemath-graphs==10.8.17` y acota numpy y networkx; el
  README y el Apéndice A indican las versiones probadas.
- Vo (1983) completo: Linear and Multilinear Algebra 13(2), 143–165.
- Jiménez González–Mróz y Bourneuf–Planken siguen siendo preprints de arXiv (se marcan
  como "Preprint"). Simić (1991) solo tiene la página inicial (21) en las fuentes consultadas.

### Recomendación 5 — Experimentos más sólidos (segunda etapa)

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

### Verificación

- La tesis compila sin errores ni caracteres faltantes: 103 páginas.
- 33 pruebas de pytest pasan.

---

## V1: Cambios respecto a la versión original (5 de marzo de 2024)

### Estructura (formato UAEM)
- Nuevo **Resumen** (≈180 palabras), **Lista de tablas** y **Lista de figuras**.
- Nuevo **Capítulo 1, Introducción**: planteamiento, justificación, hipótesis, objetivo general y particulares, estructura.
- Los antiguos capítulos 1–4 pasan a ser 2–5 (marco teórico y ejemplos).
- Nuevo **Capítulo 6**: caracterización (Teorema 6.1) con demostración, Algoritmo 6.1 y análisis de complejidad (sustituye al capítulo 5, que estaba vacío).
- Nuevo **Capítulo 7, Implementación y resultados**: oráculo, verificación (Tabla 7.1) y tiempos (Figura 7.1, pgfplots).
- Nuevo **Capítulo 8, Conclusiones y discusión**.
- Nuevo **Apéndice A** con todo el código, leído directamente de `programa_dn/` con `\lstinputlisting`.

### Capítulo 2 (antes 1) — Formas cuadráticas
- Ejemplo de polinomio: coeficientes 7, 5, −1 (decía 2, 4, 1); `5x^z{4}` → `5xz^4`; se agrega un ejemplo de grado 2.
- `q(x, y, x)` → `q(x, y, z)`.
- Ejemplo 1: matriz [[2, −8], [−8, −10]] (decía 10).
- `\sqrt(5)` → `\sqrt{5}`; `sqrt(2)` sin compilar en las matrices R de E6–E8.
- “diagonizable” → “diagonalizable”; “se dejara” → “se dejará”.
- Teorema 1.4: se agrega la dirección ⇐ que faltaba.
- Teorema 1.6: “equivalente” → “Z-equivalente”.
- Positividad de A_n y D_n: se justifica con el argumento de suma de cuadrados (el Teorema 1.4 no aplicaba).

### Capítulo 3 (antes 2) — Inflaciones y A-bloques
- E_sr^d = I + d e_s e_r^T (decía e_r^d); “nxn” → n × n.
- Fórmula de q′ con el vector x.
- Algoritmo de inflaciones: no positiva si |q_ij| ≥ 2 (decía ≥ 1).
- `ax² + bx + x` → `+ c`; λ_n = q_nn (decía = x_n); q = λ_k y_k² + q′ (decía λ_1).
- Ejemplo de Lagrange: (x₂ − 4x₃)², λ₂y₂², 7x₃², signo de 4x₃ en la tabla.
- 1/√λ_k (dos erratas); vector canónico e_k bien definido; Lema 2.7: B_q (decía B_1).
- `x{j}` → `x_j`, `x_{2}{2}` → `x_2^2`, `\sigma{i}`, `mathcal` sin barra.

### Capítulo 4 (antes 3) — Componentes triconexas
- Se declara como exposición adaptada de Hopcroft y Tarjan y se explican las correcciones de Gutwenger y Mutzel.
- Θ → O en todo el capítulo y en la lista de símbolos (la definición dada es la de O).
- Se elimina la oración duplicada de la introducción.
- Referencia rota `lemma:3.13` corregida; 6 etiquetas `fig:f1` duplicadas renombradas.

### Capítulo 5 (antes 4) — Componentes triconexas en bigráficas Dn
- **Condición de ciclo**: ahora sobre ciclos **sin cuerdas** (la definición anterior contradecía su propio ejemplo); se aclara que ese ejemplo es de tipo E8.
- Se cita a Abarca y Rivera (2016) para el D-núcleo y se enuncia su Teorema 4.2 (pegado de D-núcleo).
- **Regla de estilos corregida** para aristas virtuales (heredar el estilo de la arista real; estilos opuestos solo sin arista real) y observación con el contraejemplo de la regla de paridad.
- Se describen los tres casos (polígono, espejo, espejo degenerado).
- G1: se elimina la arista 5-9 duplicada (la volvía no positiva) y la arista fantasma en G1,2.
- Figura de estilos de G1,1: arista 2-3 punteada en el enlace y estilos de 2-3 y 3-4 corregidos en el polígono.
- G2: arista 3-4 duplicada en la componente (a) eliminada.
- 20 etiquetas `fig:f1` y 3 `figura:componentesTriconexas` duplicadas renombradas; textos y pies de figura reescritos.

### Otros
- Bibliografía: entradas completadas (Barot 1999, Ringel, Gabriel y Roiter, Gutwenger y Mutzel, Abarca 2011, Sage) y 11 nuevas (Abarca y Rivera 2014 y 2016, Barot 2001, Pérez y Rivera 2018, Makuracki y Mróz 2021, Jiménez González y Mróz 2023, Bourneuf y Planken 2025, Di Battista y Tamassia 1996, Vo 1983, Kosakowska 2012, Simson 2013).
- Hoja del jurado: se quitan los caracteres blancos “g” y “rerf”; “Dr.Daniel” → “Dr. Daniel”.
- Lista de símbolos: Φ(G), D-núcleo, árbol SPQR, nodos S/P/R, det, F[X,Y]; “¬” en lugar de `\not`.
- Preámbulo: se quitan paquetes duplicados, `inputenc` (innecesario con LuaLaTeX) y una definición errónea de `\theequation`; se agregan `pgfplots` y un estilo de `listings` para el código.
- Títulos con `\texorpdfstring` (sin advertencias de hyperref).
- Archivos temporales, copias `Kap3.tex~` y carpeta `build/` no se copiaron.

### Código (`programa_dn/`)
- Nuevo paquete con clasificador Dn, oráculo algebraico exacto, generador, A-bloques, inflaciones y Hopcroft–Tarjan corregido.
- Corrección de los errores de los notebooks: φ con números DFS (no etiquetas), vértice inicial arbitrario, búsqueda iterativa, φ calculado una sola vez.
- Pruebas con pytest, prueba exhaustiva (n ≤ 5), prueba de estrés y experimento de tiempos.

### Cuaderno de ejemplos (agregado después)
- `programa_dn/Ejemplos_DN.ipynb` (y su versión ejecutada `Ejemplos_DN.html`): ejemplos G1, G2, D7, el contraejemplo, el ejemplo E8, bigráficas aleatorias contra el oráculo, Hopcroft–Tarjan sobre G1,1 y una celda para probar bigráficas propias.
- `programa_dn/dn/visual.py`: cuatro opciones de visualización (imagen con colores, secuencia de pasos, animaciones y explorador con deslizador). También se agregó al Apéndice A.
