# Cambios respecto a la versión original (5 de marzo de 2024)

## Estructura (formato UAEM)
- Nuevo **Resumen** (≈180 palabras), **Lista de tablas** y **Lista de figuras**.
- Nuevo **Capítulo 1, Introducción**: planteamiento, justificación, hipótesis, objetivo general y particulares, estructura.
- Los antiguos capítulos 1–4 pasan a ser 2–5 (marco teórico y ejemplos).
- Nuevo **Capítulo 6**: caracterización (Teorema 6.1) con demostración, Algoritmo 6.1 y análisis de complejidad (sustituye al capítulo 5, que estaba vacío).
- Nuevo **Capítulo 7, Implementación y resultados**: oráculo, verificación (Tabla 7.1) y tiempos (Figura 7.1, pgfplots).
- Nuevo **Capítulo 8, Conclusiones y discusión**.
- Nuevo **Apéndice A** con todo el código, leído directamente de `programa_dn/` con `\lstinputlisting`.

## Capítulo 2 (antes 1) — Formas cuadráticas
- Ejemplo de polinomio: coeficientes 7, 5, −1 (decía 2, 4, 1); `5x^z{4}` → `5xz^4`; se agrega un ejemplo de grado 2.
- `q(x, y, x)` → `q(x, y, z)`.
- Ejemplo 1: matriz [[2, −8], [−8, −10]] (decía 10).
- `\sqrt(5)` → `\sqrt{5}`; `sqrt(2)` sin compilar en las matrices R de E6–E8.
- “diagonizable” → “diagonalizable”; “se dejara” → “se dejará”.
- Teorema 1.4: se agrega la dirección ⇐ que faltaba.
- Teorema 1.6: “equivalente” → “Z-equivalente”.
- Positividad de A_n y D_n: se justifica con el argumento de suma de cuadrados (el Teorema 1.4 no aplicaba).

## Capítulo 3 (antes 2) — Inflaciones y A-bloques
- E_sr^d = I + d e_s e_r^T (decía e_r^d); “nxn” → n × n.
- Fórmula de q′ con el vector x.
- Algoritmo de inflaciones: no positiva si |q_ij| ≥ 2 (decía ≥ 1).
- `ax² + bx + x` → `+ c`; λ_n = q_nn (decía = x_n); q = λ_k y_k² + q′ (decía λ_1).
- Ejemplo de Lagrange: (x₂ − 4x₃)², λ₂y₂², 7x₃², signo de 4x₃ en la tabla.
- 1/√λ_k (dos erratas); vector canónico e_k bien definido; Lema 2.7: B_q (decía B_1).
- `x{j}` → `x_j`, `x_{2}{2}` → `x_2^2`, `\sigma{i}`, `mathcal` sin barra.

## Capítulo 4 (antes 3) — Componentes triconexas
- Se declara como exposición adaptada de Hopcroft y Tarjan y se explican las correcciones de Gutwenger y Mutzel.
- Θ → O en todo el capítulo y en la lista de símbolos (la definición dada es la de O).
- Se elimina la oración duplicada de la introducción.
- Referencia rota `lemma:3.13` corregida; 6 etiquetas `fig:f1` duplicadas renombradas.

## Capítulo 5 (antes 4) — Componentes triconexas en bigráficas Dn
- **Condición de ciclo**: ahora sobre ciclos **sin cuerdas** (la definición anterior contradecía su propio ejemplo); se aclara que ese ejemplo es de tipo E8.
- Se cita a Abarca y Rivera (2016) para el D-núcleo y se enuncia su Teorema 4.2 (pegado de D-núcleo).
- **Regla de estilos corregida** para aristas virtuales (heredar el estilo de la arista real; estilos opuestos solo sin arista real) y observación con el contraejemplo de la regla de paridad.
- Se describen los tres casos (polígono, espejo, espejo degenerado).
- G1: se elimina la arista 5-9 duplicada (la volvía no positiva) y la arista fantasma en G1,2.
- Figura de estilos de G1,1: arista 2-3 punteada en el enlace y estilos de 2-3 y 3-4 corregidos en el polígono.
- G2: arista 3-4 duplicada en la componente (a) eliminada.
- 20 etiquetas `fig:f1` y 3 `figura:componentesTriconexas` duplicadas renombradas; textos y pies de figura reescritos.

## Otros
- Bibliografía: entradas completadas (Barot 1999, Ringel, Gabriel y Roiter, Gutwenger y Mutzel, Abarca 2011, Sage) y 11 nuevas (Abarca y Rivera 2014 y 2016, Barot 2001, Pérez y Rivera 2018, Makuracki y Mróz 2021, Jiménez González y Mróz 2023, Bourneuf y Planken 2025, Di Battista y Tamassia 1996, Vo 1983, Kosakowska 2012, Simson 2013).
- Hoja del jurado: se quitan los caracteres blancos “g” y “rerf”; “Dr.Daniel” → “Dr. Daniel”.
- Lista de símbolos: Φ(G), D-núcleo, árbol SPQR, nodos S/P/R, det, F[X,Y]; “¬” en lugar de `\not`.
- Preámbulo: se quitan paquetes duplicados, `inputenc` (innecesario con LuaLaTeX) y una definición errónea de `\theequation`; se agregan `pgfplots` y un estilo de `listings` para el código.
- Títulos con `\texorpdfstring` (sin advertencias de hyperref).
- Archivos temporales, copias `Kap3.tex~` y carpeta `build/` no se copiaron.

## Código (`programa_dn/`)
- Nuevo paquete con clasificador Dn, oráculo algebraico exacto, generador, A-bloques, inflaciones y Hopcroft–Tarjan corregido.
- Corrección de los errores de los notebooks: φ con números DFS (no etiquetas), vértice inicial arbitrario, búsqueda iterativa, φ calculado una sola vez.
- Pruebas con pytest, prueba exhaustiva (n ≤ 5), prueba de estrés y experimento de tiempos.

## Cuaderno de ejemplos (agregado después)
- `programa_dn/Ejemplos_DN.ipynb` (y su versión ejecutada `Ejemplos_DN.html`): ejemplos G1, G2, D7, el contraejemplo, el ejemplo E8, bigráficas aleatorias contra el oráculo, Hopcroft–Tarjan sobre G1,1 y una celda para probar bigráficas propias.
- `programa_dn/dn/visual.py`: cuatro opciones de visualización (imagen con colores, secuencia de pasos, animaciones y explorador con deslizador). También se agregó al Apéndice A.
