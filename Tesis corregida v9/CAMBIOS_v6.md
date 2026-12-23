# Cambios de la v6 respecto a la v5

La v6 aplica las correcciones del documento «Revisión matemática de enunciados y pruebas (v5)»
y agrega una demostración completa del teorema 5.1 (pegado de D-núcleo de Abarca y Rivera), que
antes solo se citaba. El código (`programa_dn`) no cambió. La versión completa pasó de 103 a
111 páginas y la versión sin código de 76 a 84; el aumento viene casi todo de la nueva
sección 5.2.

Los números de teoremas y lemas que se citan aquí son los de la v6. En los capítulos 3 y 5 la
numeración se recorre porque se agregaron lemas.

## Nueva sección 5.2: demostración del teorema 5.1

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

## Correcciones de prioridad 1: enunciados y pruebas incorrectos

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

## Correcciones de prioridad 2: huecos de argumentación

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

## Correcciones de prioridad 3 y menores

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

## Verificación

- Las dos versiones compilan con LuaLaTeX sin errores, sin caracteres faltantes y sin
  referencias sin resolver.
- Se revisaron visualmente las páginas nuevas y la paginación. Los enunciados siguen
  protegidos contra cortes de página.
