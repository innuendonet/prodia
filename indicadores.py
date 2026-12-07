"""
Catálogo de indicadores (fichas técnicas).

Lo usa el workflow de definición de indicadores: responde "¿cómo se calcula X?"
sin pasar por el agente, de forma determinística.

ESTADO: BORRADOR. Las fichas IND-P01 e IND-P02 se redactaron a partir del análisis
de la tabla de programación y deben ser validadas por el área responsable.
Para agregar un indicador: añadir su ficha aquí, su cálculo en una herramienta o vista,
y sus preguntas de prueba.
"""

from __future__ import annotations

import unicodedata

CATALOGO = {
    "IND-P01": {
        "nombre": "Horas programadas aprobadas",
        "palabras_clave": ["horas programadas", "horas aprobadas", "programacion aprobada", "horas"],
        "definicion": "Total de horas de programación asistencial en estado APROBADA en el periodo.",
        "formula": "Suma de tot_hor de los bloques con estado = APROBADA.",
        "unidad": "Horas reloj",
        "fuente": "dat_progasis_essi (vista v_prog_red3)",
        "desagregacion": "Centro, área, servicio, actividad, subactividad, grupo ocupacional, profesional, mes",
        "periodicidad": "Mensual",
        "observaciones": "Incluye programación futura (anticipada) si el periodo abarca fechas posteriores a hoy.",
        "version": "0.1 (borrador, pendiente de validación)",
    },
    "IND-P02": {
        "nombre": "Porcentaje de suspensión de la programación",
        "palabras_clave": ["suspension", "suspendida", "porcentaje de suspension", "suspensiones"],
        "definicion": "Proporción de las horas programadas que fueron suspendidas en el periodo.",
        "formula": "Horas suspendidas / (horas aprobadas + horas suspendidas) x 100.",
        "unidad": "Porcentaje",
        "fuente": "dat_progasis_essi (vista v_prog_red3); motivo en dim_motsuspro",
        "desagregacion": "Igual que IND-P01, más el motivo de suspensión",
        "periodicidad": "Mensual",
        "observaciones": (
            "En esta versión incluye ajustes administrativos (cambio de turno, reemplazo para cubrir "
            "atención, error de digitación) además de suspensiones efectivas (descanso médico, "
            "licencias, faltas). Pendiente: separar ambos tipos en la ficha oficial."
        ),
        "version": "0.1 (borrador, pendiente de validación)",
    },
}


def _normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", (texto or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def buscar_indicador(texto: str) -> dict | None:
    """Devuelve la ficha cuyo nombre o palabras clave aparecen en el texto (la más específica)."""
    t = _normalizar(texto)
    mejor, puntaje = None, 0
    for codigo, ficha in CATALOGO.items():
        for clave in [ficha["nombre"]] + ficha["palabras_clave"]:
            c = _normalizar(clave)
            if c in t and len(c) > puntaje:
                mejor, puntaje = {"codigo": codigo, **ficha}, len(c)
    return mejor


def formatear_ficha(ficha: dict) -> str:
    return (
        f"**{ficha['codigo']} · {ficha['nombre']}**\n\n"
        f"- **Definición:** {ficha['definicion']}\n"
        f"- **Fórmula:** {ficha['formula']}\n"
        f"- **Unidad:** {ficha['unidad']}\n"
        f"- **Fuente:** {ficha['fuente']}\n"
        f"- **Desagregación:** {ficha['desagregacion']}\n"
        f"- **Periodicidad:** {ficha['periodicidad']}\n"
        f"- **Observaciones:** {ficha['observaciones']}\n"
        f"- **Versión:** {ficha['version']}"
    )


def listar_indicadores() -> str:
    return "\n".join(f"- {c}: {f['nombre']}" for c, f in CATALOGO.items())
