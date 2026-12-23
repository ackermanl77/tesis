#!/bin/sh
# Regenera resultados/verificacion.txt con todas las pruebas de la tesis (unos 10 minutos).
set -e
cd "$(dirname "$0")"
{
  echo "# Verificación completa — $(date -u +%Y-%m-%dT%H:%MZ)"
  python entorno.py
  echo; echo "## pytest"; python -m pytest -q tests 2>&1 | tail -1
  echo; echo "## Exhaustivo, todas las bigráficas etiquetadas"; python exhaustivo.py 4; python exhaustivo.py 5
  echo; echo "## Aleatorias"; python estres.py 20000 12345 30; python estres.py 30000 777 9
  echo; echo "## Exhaustivo módulo isomorfismo y conmutación"; python exhaustivo_conmutacion.py 6 7
  echo; echo "## Certificados (sección 2.2.2.2), módulo isomorfismo y conmutación"; python verificar_certificados.py 7
  echo; echo "## Negativos difíciles"; python negativos.py 2000
} > resultados/verificacion.txt 2>&1
