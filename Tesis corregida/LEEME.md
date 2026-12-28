# Tesis corregida — Clasificación algorítmica en gráficas de tipo Dn

Versión vigente de la tesis (v17), para el grado de Licenciado en Ciencias. Sigue el formato de la
guía de la Facultad de Ciencias. El historial de cambios de todas las versiones, de la v1 a la
v17, está en `CAMBIOS.md`.

```
Tesis corregida/
├── tesis/            Fuentes LaTeX y PDF: TesisLic.pdf (completa, 170 págs.) y
│   │                 TesisLic_sin_codigo.pdf (sin el apéndice de código, 126 págs.)
│   ├── Cap1_Introduccion/      Capítulo 1
│   ├── Cap2_Fundamentacion/    Capítulo 2, un archivo por subsección (2.1.1, 2.1.2, 2.2.1, 2.2.2)
│   ├── Cap3_Metodologia/       Capítulo 3
│   ├── Cap4_Resultados/        Capítulo 4
│   ├── Cap5_Conclusiones/      Capítulo 5
│   └── Cap6_Discusion/         Capítulo 6
├── programa_dn/      Código en Python (también aparece completo en el Apéndice A) y los cuadernos
│                     Ejemplos_DN.ipynb y Casos_representativos.ipynb
├── CAMBIOS.md        Historial de cambios de todas las versiones (v1 a v17)
└── LEEME.md          Este archivo
```

## Compilar la tesis (Windows, MiKTeX)

1. Abrir `tesis/TesisLic.tex` en TeXstudio (o TeXworks).
2. Elegir **LuaLaTeX** como compilador (Opciones › Configurar › Compilar › Compilador por defecto)
   y **BibTeX** para la bibliografía. Secuencia: LuaLaTeX → BibTeX → LuaLaTeX → LuaLaTeX → LuaLaTeX (la última pasada coloca las
   referencias «Citado en…» de la bibliografía).
   Desde la terminal basta con: `latexmk -lualatex TesisLic.tex`.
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
`pip install -e ".[pruebas,notebook]"` dentro de `programa_dn`. Detalles en `programa_dn/README.md`.

## Qué se verificó

- La tesis compila sin errores ni caracteres faltantes con LuaLaTeX (TeX Live 2023): 170 páginas (126 sin el código).
- 39 pruebas unitarias de pytest (`programa_dn/tests/`), todas aprobadas.
- Verificación exhaustiva contra el criterio algebraico (`exhaustivo.py`,
  `exhaustivo_conmutacion.py`, `negativos.py`): todas las bigráficas con n = 4 y n = 5
  (59 778 casos), todas las de n = 6 y n = 7 salvo isomorfismo y conmutación
  (197 133 representantes), 10 000 negativos difíciles y 50 000 casos aleatorios con
  n ≤ 30: 0 discrepancias.
  Los registros están en `programa_dn/resultados/`.
