# Cambios de la v10 respecto a la v9

La v10 aplica el formato de la guía de la Facultad de Ciencias
(`Plantilla Tesis Maestría y Doctorado/Formato-de-tesis.pdf`). La versión completa tiene
168 páginas y la versión sin código, 124.

## Tipografía y página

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

## Portada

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

## Estructura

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

## Figuras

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

## Resumen

- Se reescribió con 188 palabras (la guía pide de 150 a 200). Contesta qué se hizo, por
  qué, cómo, qué se aprendió y por qué importa.
- El abstract se ajustó igual (183 palabras).

## Otras correcciones

- En la bibliografía, Roussopoulos 1973 y Lehot 1974 estaban repetidos. Se dejó una sola
  entrada de cada uno, con su DOI.
- La tabla de raíces positivas de la subsección 2.1.2 quedó centrada; antes estaba metida
  en el párrafo.

## Comprobaciones

- Las dos versiones compilan sin errores ni referencias indefinidas.
- Las 44 entradas de la bibliografía tienen su «Citado en…».
- Ninguno de los 46 teoremas, lemas, proposiciones, corolarios y definiciones queda
  partido entre dos páginas.
- Las 39 pruebas del programa pasan.

## Pendiente

- Mes y año de la portada.
- El logo del IICBA (`iicba.png`) sale a unos 175 ppp en la portada. Si hay una versión de
  mayor resolución, conviene sustituirla.
- La comparación con Makuracki–Mróz, cuando se tenga el artículo.
- La guía habla de «Licenciado en Ciencias». La portada ya lo decía así, pero conviene
  confirmar el grado y el área terminal con la coordinación.
