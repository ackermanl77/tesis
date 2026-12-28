"""Clasificación algorítmica de bigráficas de tipo Dynkin D_n.

Módulos:
    bigrafica      -- representación de bigráficas y formas unitarias.
    criterio_algebraico -- criterio algebraico independiente (positividad y determinante).
    generador      -- bigráficas aleatorias por flaciones (casos de prueba).
    abloques       -- A-bloques y reconocimiento del tipo A (Corolario 2.1.23).
    hopcroft_tarjan -- búsqueda en profundidad, lowpt y orden phi (subsección 2.2.1).
    clasificador   -- reconocimiento del tipo D_n con bloques y árbol SPQR.
    certificado    -- certificados verificables de la respuesta (sección 2.2.2.2).
"""
from .bigrafica import Bigrafica
from .criterio_algebraico import tipo_dynkin_algebraico, es_tipo_D_algebraico
from .abloques import es_A_bloque, es_tipo_A
from .clasificador import es_tipo_D, clasificar_D
from .certificado import certificado, verificar

__all__ = ["Bigrafica", "tipo_dynkin_algebraico", "es_tipo_D_algebraico",
           "es_A_bloque", "es_tipo_A", "es_tipo_D", "clasificar_D",
           "certificado", "verificar"]
