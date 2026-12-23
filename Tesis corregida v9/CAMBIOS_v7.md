# Cambios de la v7 respecto a la v6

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
