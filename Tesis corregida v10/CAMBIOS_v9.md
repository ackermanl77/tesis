# Cambios de la v9 respecto a la v8

- **Figura 3.8 en TikZ.** Las cuatro subfiguras del ejemplo de fusión de dos A-bloques
  (`graph14.png` a `graph17.png`, de unos 125–130 ppp) se redibujaron como TikZ vectorial
  en `Kap2/Kap2.tex`, con la misma disposición de los vértices. Los PNG se borraron de
  `Figuras/` porque ya no se usan.
- **Comprobación.** Antes de dibujarlas se verificaron las aristas con matrices: aplicar
  T₂₃⁻ a la gráfica original da (b), T₃₂⁺ da (c) y T₂₁⁺ da (d), que es el A-bloque F₄,₂.
  Las cuatro coinciden con las imágenes originales, así que el contenido de la figura no
  cambió.
- En el código, cuatro referencias a la numeración vieja de la tesis se actualizaron (Corolario
  2.13 → 3.14, Algoritmo 2.1 → 3.1, Lema 2.8 → 3.9) en `README.md`, `dn/__init__.py`,
  `dn/inflaciones.py` y `dn/clasificador.py`.
- Las dos versiones compilan sin errores: 121 páginas la completa y 86 sin código, con las
  42 referencias de regreso de la bibliografía.

## Pendiente

- Comparación con el algoritmo de Makuracki–Mróz (Math. Comp. 90 (2021) 389–412). El texto
  completo no es de acceso abierto; se agregará cuando se tenga el artículo.
- Subida a GitHub: la tesis va en `ackermanl77/tesis` (carpeta `Tesis corregida v9/`) y el
  programa en `ackermanl77/program_Dn`, con la integración continua ya en
  `.github/workflows/pruebas.yml`.
