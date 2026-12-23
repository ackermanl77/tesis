# Cambios de la versión 4 (respecto a `Tesis corregida v3`)

Esta versión aplica únicamente **correcciones ortográficas y de puntuación**. No se
modificó el contenido matemático, la estructura, la bibliografía ni el código. Los archivos
afectados son `tesis/Kap1/Kap1.tex`, `tesis/Kap2/Kap2.tex`, `tesis/Kap4/Kap4.tex`,
`tesis/Kap5/Kap5.tex` y `tesis/EncabezadoTesisMSc.tex` (un comentario).

## 1. Tildes (acentos)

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

## 2. Homófonos y palabras

- «**por que** son de tipo» → «**porque** son de tipo» (Kap2).
- «**por que** si este fuera el caso» → «**porque** si este fuera el caso» (Kap2).
- «¿Qué efecto tiene T… **si** sobre una forma?» → se eliminó el «si» sobrante (Kap2).

## 3. Concordancia de género y número

- «algunos **curso** básicos» → «algunos **cursos** básicos» (Kap1).
- «radica en que **permite** dar» → «radica en que **permiten** dar» (Kap1).
- «**a el** grafo circular» → «**al** grafo circular» (Kap2).
- «gráficas **biconexa ($2$-conexos)**» → «gráficas **biconexas ($2$-conexas)**» (Kap2).
- «dos componentes **conexos**» → «dos componentes **conexas**» (Kap2).
- «otra **subgrafo biconexo**» → «otra **subgráfica biconexa**» (Kap2).
- «componentes **biconexos**» → «componentes **biconexas**» (Kap2).
- «al quitarlos la **deja** desconectada» → «al quitarlos la **dejan** desconectada» (Kap2).
- «cada Kᵢ es **biconexo**» → «cada Kᵢ es **biconexa**» (Kap5).

## 4. Mayúsculas y minúsculas

- «codificada en G: **La** existencia» → «…: **la** existencia» (Kap1).
- «muy sencilla: **Se** parte» → «…: **se** parte» (Kap2).
- «**Euclidiano**/**Euclidiana**» → «**euclidiano**/**euclidiana**» (adjetivo, Kap1, cuatro veces).
- «diagramas **Extendidos**» y «diagrama de Dynkin **Extendido**» → «**extendidos**»/«**extendido**» (Kap1, tres veces).

## 5. Guion y unión de palabras

- «**Bi-gráficas** asociadas» → «**Bigráficas** asociadas» (sin guion, Kap1).
- «**sub-bigráfica**» → «**subbigráfica**» (sin guion, Kap1).

## 6. Puntuación y espaciado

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

## 7. Norma vigente (OLE 2010)

- «**sólo**» → «**solo**» (sin tilde, en todo el documento; la tesis ya usaba «solo» en el resto).
- «grado menor **a** 3» → «grado menor **que** 3» (Kap1).

## 8. Ajustes menores de estilo (no ortográficos)

- «**los cuales** son …» → «**que** son …» (Kap4).
- «**el cual** es …» → «**que** es …» (Kap4).

## Pendiente (no se modificó)

- `Kap1` (§1, radicales): la oración «…sabemos que q_Δ(x₁,x₂,x₃,x₄) donde x₁=x₂=x₃=x₄=1»
  queda incompleta; conviene completarla, por ejemplo «…sabemos que q_Δ(x₁,x₂,x₃,x₄) = 0
  cuando x₁ = x₂ = x₃ = x₄ = 1». Se dejó sin tocar para no alterar el contenido.

## Verificación

- Los dos PDF (`TesisMSc.pdf`, 103 páginas, y `TesisMSc_sin_codigo.pdf`, 76 páginas) se
  recompilaron con la secuencia `lualatex → bibtex → lualatex → lualatex` en MiKTeX, sin
  errores ni caracteres faltantes. Nota: `latexmk` no se usó porque requiere Perl, que no
  está instalado; la secuencia manual produce el mismo resultado.
