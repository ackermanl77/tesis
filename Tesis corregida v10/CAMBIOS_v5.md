# Cambios de la v5 respecto a la v4

La v5 aplica la revisión ortográfica de la v4 (documento «Revisión ortográfica de la tesis (v4)»).
Solo se tocaron los archivos `tesis/Kap1` a `tesis/Kap5`. El contenido matemático, el código
y la paginación se dejaron igual. Las páginas son las mismas: 103 en la versión completa y
76 en la versión sin código.

## Qué se aplicó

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

## Qué NO se cambió, a propósito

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

## Verificación

- Las dos versiones se compilaron con LuaLaTeX, sin errores, sin caracteres faltantes y sin
  referencias sin resolver.
- Se revisó otra vez la paginación. No hay páginas vacías ni enunciados partidos entre páginas.
