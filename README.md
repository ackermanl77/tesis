# tesis

Tesis de Licenciatura en Ciencias de Rey David Gutiérrez Torres (UAEM, IICBA):
**Clasificación algorítmica en gráficas de tipo D_n**.
Asesor: Dr. Antonio Daniel Rivera López.

## Versión actual

La versión vigente está en [`Tesis corregida v11/`](Tesis%20corregida%20v11/):

- `tesis/TesisLic.pdf`: tesis completa, con el apéndice de código (168 páginas).
- `tesis/TesisLic_sin_codigo.pdf`: la misma tesis sin el apéndice de código (124 páginas).
- `tesis/`: fuentes LaTeX (KOMA-Script, LuaLaTeX, natbib).
- `programa_dn/`: copia del programa que acompaña a la tesis. El apéndice la lee desde
  `../programa_dn/`, por eso está aquí. La versión que se mantiene es la del repositorio
  [`ackermanl77/program_Dn`](https://github.com/ackermanl77/program_Dn).
- `LEEME.md`: cómo compilar y cómo correr el programa.
- `CAMBIOS*.md`: historial de cambios de cada versión.

La v11 sigue el formato de la guía de la Facultad de Ciencias (Arial 12, doble espacio,
márgenes de 3 cm, seis capítulos). Las versiones anteriores se conservan en
`Tesis corregida v9/` y `Tesis corregida v10/`.

### Compilar

En `Tesis corregida v11/tesis/`, para cada uno de `TesisLic_sin_codigo` y `TesisLic`:
`lualatex` → `bibtex` → `lualatex` → `lualatex` → `lualatex` → `lualatex`. Hay que borrar
`Kap*/*.aux` y `Resumen/*.aux` entre uno y otro, porque los dos documentos comparten
esos capítulos.

## Otras carpetas

Las demás carpetas (`Plantilla Tesis Maestría y Doctorado`, `Programa`,
`interactiveDynkin`, etc.) son el material de trabajo anterior y se conservan sin cambios.
