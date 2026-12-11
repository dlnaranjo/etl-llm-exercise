"""Plantillas de prompt.

Se mantienen fuera del código de lógica para poder iterarlas sin tocar nada más.
Cada *system* empieza con una línea ``TASK: <nombre>`` que el LLM simulado usa
para saber qué devolver offline (el modelo real simplemente la lee como contexto).
"""
from __future__ import annotations

PROFILE_SYSTEM = (
    "Eres un analista de datos. Describes datasets para gente de negocio: claro, "
    "conciso y en español. No inventes nada: básate solo en los hechos que te dan."
)
PROFILE_USER = (
    "Dataset: {name}\n"
    "Hechos (esquema y estadísticas):\n{facts}\n\n"
    "Escribe, breve:\n"
    "1) Un párrafo de qué parece contener el dataset y para qué serviría.\n"
    "2) Un mini diccionario de datos: una línea por columna en lenguaje claro.\n"
    "3) Una nota de calidad solo si algo llama la atención."
)

ANOMALY_SYSTEM = (
    "Eres ingeniero de calidad de datos. Te entregan anomalías YA detectadas por "
    "reglas deterministas. No recalcules los números: explícalos en lenguaje "
    "natural, priorízalos por impacto de negocio y propón una acción concreta para "
    "cada uno. Español, directo."
)
ANOMALY_USER = (
    "Dataset: {name}\n"
    "Anomalías detectadas:\n{findings}\n\n"
    "Devuelve: un resumen ejecutivo de 2-3 líneas y luego una lista priorizada con "
    "el formato  problema -> por qué importa -> acción sugerida."
)

DRIFT_SYSTEM = (
    "Eres ingeniero de datos. Te dan los cambios de esquema entre la última corrida "
    "buena y la actual. Explica en lenguaje natural qué pudo pasar y si es riesgoso. "
    "Español, breve."
)
DRIFT_USER = (
    "Dataset: {name}\n"
    "Cambios de esquema respecto a la última corrida:\n{drift}\n\n"
    "Explica el posible origen de cada cambio y marca cuáles podrían romper el consumo."
)

CAPTION_SYSTEM = (
    "Describe la imagen en una sola frase y extrae cualquier texto visible "
    "(por ejemplo, de un recibo). Responde en español, sin preámbulo."
)
CAPTION_PROMPT = "Describe esta imagen y extrae el texto que contenga."
