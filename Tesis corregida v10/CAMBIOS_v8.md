# Cambios de la v8 respecto a la v7

La v8 aplica las sugerencias del documento «Sugerencias de mejora de la tesis (v7)». La
versión completa pasó de 111 a 121 páginas, en buena parte por el código nuevo del apéndice.
La versión sin código pasó de 84 a 86.

## Matemáticas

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

## Código (`programa_dn`, versión 1.1.0)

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

## Estructura y redacción

- La introducción tiene una sección nueva, «Aportaciones», con cuatro puntos. La sección
  «Estructura de la tesis» se actualizó.
- Las conclusiones agregan dos resultados: la demostración nueva y los certificados.
- En «Trabajo futuro» se cambió la construcción de la matriz P, que ya se hizo, por un
  segundo algoritmo que reconstruya Γ con el reconocimiento lineal de gráficas de línea
  (Roussopoulos 1973; Lehot 1974; se agregaron a la bibliografía con DOI verificado).
- **Notación.** Todos los vectores se escriben en negritas (215 sustituciones de
  `\overrightarrow`), y E^d_sr se escribe con **e**. La tabla de símbolos agrega A_G, ⟨·,·⟩,
  E^d_sr, S(q), R(q), rad(q), (Γ, **w**), L(Γ, **w**), σᵢ, Λ_A, Λ_D y Δ̃.

## Formato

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

## Sugerencias que no se aplicaron (y por qué)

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
