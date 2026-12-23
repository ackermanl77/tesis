# Tesis corregida v10 — Clasificación algorítmica en gráficas de tipo Dn

Décima versión de la tesis. Aplica el formato de la guía de la Facultad de Ciencias (Arial 12,
doble espacio, márgenes de 3 cm, portada y estructura de seis capítulos), redibuja en TikZ las
figuras de baja resolución y reescribe el resumen (`CAMBIOS_v10.md`). Ni los archivos originales
ni las carpetas v1 a v9 se modificaron.

```
Tesis corregida v10/
├── tesis/            Fuentes LaTeX y PDF: TesisMSc.pdf (completa, 168 págs.) y
│                     TesisMSc_sin_codigo.pdf (sin el apéndice de código, 124 págs.)
├── programa_dn/      Código en Python (también aparece completo en el Apéndice A)
├── CAMBIOS.md        Cambios de la v1 respecto a la versión original
├── CAMBIOS_v2.md     Cambios de la v2 respecto a la v1
├── CAMBIOS_v3.md     Cambios de la v3 respecto a la v2
├── CAMBIOS_v4.md     Cambios de la v4 respecto a la v3
├── CAMBIOS_v5.md     Cambios de la v5 respecto a la v4
├── CAMBIOS_v6.md     Cambios de la v6 respecto a la v5
├── CAMBIOS_v7.md     Cambios de la v7 respecto a la v6
├── CAMBIOS_v8.md     Cambios de la v8 respecto a la v7
├── CAMBIOS_v9.md     Cambios de la v9 respecto a la v8
├── CAMBIOS_v10.md    Cambios de esta versión respecto a la v9
└── LEEME.md          Este archivo
```

## Compilar la tesis (Windows, MiKTeX)

1. Abrir `tesis/TesisMSc.tex` en TeXstudio (o TeXworks).
2. Elegir **LuaLaTeX** como compilador (Opciones › Configurar › Compilar › Compilador por defecto)
   y **BibTeX** para la bibliografía. Secuencia: LuaLaTeX → BibTeX → LuaLaTeX → LuaLaTeX → LuaLaTeX (la última pasada coloca las
   referencias «Citado en…» de la bibliografía).
   Desde la terminal basta con: `latexmk -lualatex TesisMSc.tex`.
3. MiKTeX instala automáticamente los paquetes que falten (pgfplots, algorithm2e, listings,
   tkz-graph, doclicense, fontspec, setspace, etc.); si pregunta, aceptar la instalación.
   La letra es Arial, que ya viene con Windows; en otros sistemas se usa Liberation Sans.
4. Importante: la tesis lee el código y las tablas de tiempos desde `../programa_dn/`,
   así que las carpetas `tesis` y `programa_dn` deben quedar una junto a la otra.

## Instalar y probar el programa (Windows)

En `programa_dn/` hacer doble clic en `instalar_windows.bat` (o ejecutarlo desde
"Anaconda Prompt"). Crea un entorno virtual `.venv`, instala `numpy`, `networkx`,
`passagemath-graphs` (la parte de SageMath con el árbol SPQR) y `pytest`, y corre las pruebas.
Si `passagemath-graphs` no se instala en Windows, usar WSL (Ubuntu) con
`pip install -r requirements.txt`. Detalles en `programa_dn/README.md`.

## Qué se verificó

- La tesis compila sin errores ni caracteres faltantes con LuaLaTeX (TeX Live 2023): 103 páginas.
- 35 pruebas de pytest, todas las bigráficas con n = 4 y n = 5 (59 778 casos), todas las de
  n = 6 y n = 7 salvo isomorfismo y conmutación (197 133 representantes), 10 000 negativos
  difíciles y
  50 000 casos aleatorios con n ≤ 30: 0 discrepancias entre el algoritmo y el oráculo algebraico.
  Los registros están en `programa_dn/resultados/`.
