"""Versiones de Python, sistema y bibliotecas, para reportarlas junto a los resultados."""
import json, platform, sys
from importlib.metadata import version, PackageNotFoundError

PAQUETES = ["numpy", "networkx", "passagemath-graphs", "pytest", "matplotlib"]


def entorno():
    d = {"python": platform.python_version(), "implementacion": platform.python_implementation(),
         "sistema": f"{platform.system()} {platform.release()}", "maquina": platform.machine(),
         "procesador": platform.processor() or "desconocido"}
    for p in PAQUETES:
        try:
            d[p] = version(p)
        except PackageNotFoundError:
            d[p] = "no instalado"
    return d


if __name__ == "__main__":
    for k, v in entorno().items():
        print(f"{k}: {v}")
    if "--json" in sys.argv:
        print(json.dumps(entorno(), indent=2))
