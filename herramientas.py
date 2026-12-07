"""
ProdIA - Herramientas del agente (Proyecto integrador M2)

Herramientas incluidas en esta versión:
  - buscar_profesional      : encuentra profesionales por nombre dentro del ámbito del usuario.
  - consultar_programacion  : horas programadas (aprobadas, suspendidas, otras) con filtros y agrupaciones.
  - generar_reporte         : acción sensible SIMULADA (guarda un .md); requiere confirmación del usuario.

Principios de diseño:
  - Las cifras las calcula PostgreSQL; el LLM solo elige parámetros y redacta.
  - El ámbito del usuario (rol) llega por el contexto de ejecución (ToolRuntime),
    no por los argumentos: el modelo no lo ve ni lo puede cambiar.
  - Todo lo que escribe el usuario viaja como parámetro SQL (%s), nunca pegado al SQL.
  - Columnas para agrupar y filtrar: lista blanca cerrada.
  - Los errores se devuelven como mensajes controlados, nunca como excepción cruda.

Variables de entorno (.env):
  PRODIA_DB_URI   cadena de conexión PostgreSQL (usuario de solo lectura)
"""

from __future__ import annotations

import atexit
import json
import os
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal, Optional

from langchain.tools import ToolRuntime, tool
from psycopg import OperationalError
from psycopg.errors import QueryCanceled
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

# ============================================================
# 1. Configuración
# ============================================================

VISTA = "v_prog_red3"             # la vista ya filtra id_red = 3 por dentro
MAX_DIAS_PERIODO = 731            # 24 meses como máximo por consulta
MAX_FILAS = 50                    # filas máximas devueltas al modelo
MAX_AGRUPACIONES = 3

ESTADO_APROBADA = "APROBADA"
ESTADO_SUSPENDIDA = "SUSPENDIDA"

# Lista blanca: nombre que ve el modelo -> columna de la vista
COLUMNAS_AGRUPABLES = {
    "mes": "mes",
    "centro": "centro",
    "area": "area",
    "servicio": "servicio",
    "actividad": "actividad",
    "subactividad": "subactividad",
    "grupo_ocupacional": "grupo_ocupacional",
    "profesional": "profesional",
    "franja_horaria": "franja_horaria",
    "tipo_hora": "tipo_hora",
    "motivo_suspension": "motivo_suspension",
}

_pool: Optional[ConnectionPool] = None


def obtener_pool() -> ConnectionPool:
    """Pool de conexiones de solo lectura, con límite de tiempo por consulta."""
    global _pool
    if _pool is None:
        uri = os.environ.get("PRODIA_DB_URI")
        if not uri:
            raise RuntimeError("Falta la variable de entorno PRODIA_DB_URI")
        _pool = ConnectionPool(
            conninfo=uri,
            min_size=1,
            max_size=5,
            kwargs={
                "autocommit": True,
                # solo lectura + máximo 15 s por consulta
                "options": "-c default_transaction_read_only=on -c statement_timeout=15000",
            },
            open=True,
        )
        atexit.register(_pool.close)   # cierre ordenado al salir
        _pool.wait(timeout=10)   # si no conecta en 10 s, falla una sola vez con un error claro
    return _pool


# ============================================================
# 2. Contexto del usuario (rol y ámbito)
# ============================================================

@dataclass
class Contexto:
    """Quién pregunta y qué puede ver. Lo fija la aplicación, nunca el modelo."""
    usuario: str
    rol: Literal["servicio", "area", "centro", "red"]
    id_cas: Optional[int] = None      # obligatorio para servicio, area y centro
    id_area: Optional[int] = None     # obligatorio para area
    id_servic: Optional[int] = None   # obligatorio para servicio


def filtro_ambito(ctx: Contexto) -> tuple[str, list]:
    """Condición SQL que limita los datos al ámbito del rol."""
    if ctx.rol == "red":
        return "TRUE", []
    if ctx.id_cas is None:
        raise ValueError("El contexto no tiene centro asistencial (id_cas)")
    if ctx.rol == "centro":
        return "id_cas = %s", [ctx.id_cas]
    if ctx.rol == "area":
        if ctx.id_area is None:
            raise ValueError("El contexto no tiene área (id_area)")
        return "id_cas = %s AND id_area = %s", [ctx.id_cas, ctx.id_area]
    if ctx.rol == "servicio":
        if ctx.id_servic is None:
            raise ValueError("El contexto no tiene servicio (id_servic)")
        return "id_cas = %s AND id_servic = %s", [ctx.id_cas, ctx.id_servic]
    raise ValueError(f"Rol desconocido: {ctx.rol}")


# ============================================================
# 3. Utilidades de validación y normalización
# ============================================================

class ErrorValidacion(Exception):
    """Error de entrada que el agente debe explicar o resolver preguntando al usuario."""


def normalizar(texto: str) -> str:
    """'Cardiología' -> 'CARDIOLOGIA'; 'Muñoz' -> 'MUNOZ'."""
    t = unicodedata.normalize("NFD", texto.upper().strip())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def columna_normalizada(col: str) -> str:
    """La misma normalización aplicada a una columna de texto en SQL."""
    return f"TRANSLATE({col}, 'ÁÉÍÓÚÜÑ', 'AEIOUUN')"


def validar_periodo(fecha_inicio: str, fecha_fin: str) -> tuple[date, date]:
    """Fechas ISO (AAAA-MM-DD), inicio <= fin, rango máximo de 24 meses."""
    try:
        ini = date.fromisoformat(fecha_inicio)
        fin = date.fromisoformat(fecha_fin)
    except (TypeError, ValueError):
        raise ErrorValidacion("Las fechas deben tener el formato AAAA-MM-DD.")
    if ini > fin:
        raise ErrorValidacion("La fecha de inicio es posterior a la fecha de fin.")
    if (fin - ini).days > MAX_DIAS_PERIODO:
        raise ErrorValidacion("El periodo máximo por consulta es de 24 meses; acota el rango.")
    return ini, fin


def _a_json(valor):
    """Decimal -> int o float (las cifras deben llegar como números, no como texto)."""
    if isinstance(valor, Decimal):
        return int(valor) if valor == valor.to_integral_value() else float(valor)
    return str(valor)  # fechas y otros tipos


def respuesta(datos: dict) -> str:
    """Las herramientas devuelven JSON legible para el modelo."""
    return json.dumps(datos, ensure_ascii=False, default=_a_json)


def error_controlado(mensaje: str) -> str:
    return respuesta({"ok": False, "error": mensaje})


# ============================================================
# 4. Lógica de las herramientas (funciones puras, fáciles de probar)
# ============================================================

def _buscar_profesional(ctx: Contexto, nombre: str) -> dict:
    palabras = [p for p in normalizar(nombre).split() if len(p) >= 2]
    if not palabras:
        raise ErrorValidacion("Indica al menos un apellido o nombre de dos o más letras.")

    ambito_sql, ambito_params = filtro_ambito(ctx)
    cond_nombre = " AND ".join(f"{columna_normalizada('pe.nombre')} LIKE %s" for _ in palabras)

    # Orden pensado para el índice idx_progasis_r3_prof (id_profesional, fec_pro):
    #   1) candidatos por nombre en dim_personal (~15 mil filas, rápido),
    #   2) se conservan solo los que tienen programación reciente en su ámbito (EXISTS por índice),
    #   3) el detalle (servicios, centros) se calcula solo para esos pocos candidatos (LATERAL).
    sql = f"""
        WITH candidatos AS (
            SELECT pe.id_person, TRIM(pe.nombre) AS nombre
            FROM dim_personal pe
            WHERE {cond_nombre}
              AND EXISTS (
                  SELECT 1 FROM {VISTA} v
                  WHERE v.id_profesional = pe.id_person
                    AND v.fec_pro >= CURRENT_DATE - INTERVAL '12 months'
                    AND {ambito_sql}
              )
        )
        SELECT c.id_person AS id_profesional, c.nombre,
               d.grupo_ocupacional, d.servicios, d.centros
        FROM candidatos c
        CROSS JOIN LATERAL (
            SELECT MIN(v.grupo_ocupacional)              AS grupo_ocupacional,
                   STRING_AGG(DISTINCT v.servicio, ', ') AS servicios,
                   STRING_AGG(DISTINCT v.centro, ', ')   AS centros
            FROM {VISTA} v
            WHERE v.id_profesional = c.id_person
              AND v.fec_pro >= CURRENT_DATE - INTERVAL '12 months'
              AND {ambito_sql}
        ) d
        ORDER BY ({columna_normalizada('c.nombre')} LIKE %s) DESC, c.nombre
    """
    prefijo = f"{palabras[0]}%"
    # orden de los parámetros = orden de los %s en el SQL (primero quienes EMPIEZAN con
    # la primera palabra buscada, es decir, con ese primer apellido)
    params = [f"%{p}%" for p in palabras] + ambito_params + ambito_params + [prefijo]

    with obtener_pool().connection() as conn:
        filas = conn.cursor(row_factory=dict_row).execute(sql, params).fetchall()

    if not filas:
        nota = "No hay profesionales con ese nombre y programación reciente dentro de su ámbito."
    elif len(filas) == 1:
        nota = "Un profesional encontrado: use su id_profesional en consultar_programacion."
    else:
        nota = ("Varias coincidencias: no elija por su cuenta. Muestre las opciones o, si son "
                "muchas, pida al usuario otro dato (segundo apellido, nombre o servicio).")
    return {"ok": True, "coincidencias": len(filas), "profesionales": filas, "nota": nota}


def _consultar_programacion(
    ctx: Contexto,
    fecha_inicio: str,
    fecha_fin: str,
    agrupar_por: Optional[list[str]] = None,
    centro: Optional[str] = None,
    area: Optional[str] = None,
    servicio: Optional[str] = None,
    actividad: Optional[str] = None,
    grupo_ocupacional: Optional[str] = None,
    id_profesional: Optional[int] = None,
) -> dict:
    ini, fin = validar_periodo(fecha_inicio, fecha_fin)

    agrupar_por = agrupar_por or []
    if len(agrupar_por) > MAX_AGRUPACIONES:
        raise ErrorValidacion(f"Se puede agrupar por {MAX_AGRUPACIONES} dimensiones como máximo.")
    invalidas = [a for a in agrupar_por if a not in COLUMNAS_AGRUPABLES]
    if invalidas:
        raise ErrorValidacion(
            f"No se puede agrupar por {invalidas}. Opciones: {sorted(COLUMNAS_AGRUPABLES)}."
        )
    columnas = [COLUMNAS_AGRUPABLES[a] for a in agrupar_por]
    if "profesional" in agrupar_por:
        columnas.insert(columnas.index("profesional"), "id_profesional")

    # --- Filtros: periodo (usa el índice), ámbito del rol y filtros opcionales ---
    condiciones = ["fec_pro >= %s", "fec_pro < %s"]
    params: list = [ini, fin + timedelta(days=1)]

    ambito_sql, ambito_params = filtro_ambito(ctx)
    condiciones.append(ambito_sql)
    params += ambito_params

    filtros_texto = {
        "centro": centro, "area": area, "servicio": servicio,
        "actividad": actividad, "grupo_ocupacional": grupo_ocupacional,
    }
    for columna, valor in filtros_texto.items():
        if valor:
            condiciones.append(f"{columna_normalizada(columna)} LIKE %s")
            params.append(f"%{normalizar(valor)}%")

    if id_profesional is not None:
        condiciones.append("id_profesional = %s")
        params.append(id_profesional)

    select_dims = ", ".join(columnas) + ", " if columnas else ""
    group_by = f"GROUP BY {', '.join(columnas)}" if columnas else ""

    sql = f"""
        WITH agregado AS (
            SELECT {select_dims}
                   COALESCE(SUM(horas_programadas) FILTER (WHERE estado = %s), 0) AS horas_aprobadas,
                   COALESCE(SUM(horas_programadas) FILTER (WHERE suspendida), 0)   AS horas_suspendidas,
                   COALESCE(SUM(horas_programadas) FILTER (
                       WHERE estado NOT IN (%s, %s) OR estado IS NULL), 0)           AS horas_otros_estados,
                   COUNT(*)                                                         AS bloques
            FROM {VISTA}
            WHERE {' AND '.join(condiciones)}
            {group_by}
        )
        SELECT *,
               ROUND(100.0 * horas_suspendidas
                     / NULLIF(horas_aprobadas + horas_suspendidas, 0), 1) AS pct_suspension,
               COUNT(*) OVER ()                                           AS total_grupos
        FROM agregado
        ORDER BY horas_aprobadas DESC
        LIMIT {MAX_FILAS}
    """
    params = [ESTADO_APROBADA, ESTADO_APROBADA, ESTADO_SUSPENDIDA] + params

    with obtener_pool().connection() as conn:
        filas = conn.cursor(row_factory=dict_row).execute(sql, params).fetchall()

    total_grupos = filas[0]["total_grupos"] if filas else 0
    for f in filas:
        f.pop("total_grupos", None)

    sin_datos = not filas or (len(filas) == 1 and filas[0]["bloques"] == 0)
    return {
        "ok": True,
        "periodo": {"desde": ini, "hasta": fin},
        "agrupado_por": agrupar_por or ["total"],
        "filas": [] if sin_datos else filas,
        "grupos_totales": 0 if sin_datos else total_grupos,
        "truncado": total_grupos > MAX_FILAS,
        "notas": (
            "Sin programación para esos filtros dentro del ámbito del usuario."
            if sin_datos else
            "Horas en horas reloj. 'Aprobadas' = programación vigente; "
            "'suspendidas' incluye ajustes administrativos (cambio de turno, reemplazos, "
            "error de digitación) y suspensiones efectivas."
        ),
    }


# ============================================================
# 5. Herramientas para el agente (envoltorios con manejo de errores)
# ============================================================

def _ejecutar(funcion, *args, **kwargs) -> str:
    try:
        return respuesta(funcion(*args, **kwargs))
    except ErrorValidacion as e:
        return error_controlado(str(e))
    except QueryCanceled:      # superó statement_timeout
        return error_controlado(
            "La consulta tardó demasiado. Acote el periodo o agregue filtros (servicio, actividad)."
        )
    except (PoolTimeout, OperationalError):   # no hay conexión con la base
        return error_controlado(
            "No se pudo conectar con la base de datos. Intente nuevamente en unos minutos."
        )
    except Exception as e:     # cualquier otro error: mensaje controlado, sin detalles internos
        return error_controlado(f"No se pudo completar la consulta ({type(e).__name__}).")


@tool
def buscar_profesional(nombre: str, runtime: ToolRuntime[Contexto]) -> str:
    """Busca profesionales por nombre o apellido dentro del ámbito del usuario.

    Úsala antes de consultar datos de un profesional específico para obtener su
    id_profesional. Si hay varias coincidencias, pide al usuario que elija.

    Args:
        nombre: Apellidos y/o nombres, en cualquier orden. Ej.: "Garcia Lopez".
    """
    return _ejecutar(_buscar_profesional, runtime.context, nombre)


@tool
def consultar_programacion(
    fecha_inicio: str,
    fecha_fin: str,
    runtime: ToolRuntime[Contexto],
    agrupar_por: Optional[list[str]] = None,
    centro: Optional[str] = None,
    area: Optional[str] = None,
    servicio: Optional[str] = None,
    actividad: Optional[str] = None,
    grupo_ocupacional: Optional[str] = None,
    id_profesional: Optional[int] = None,
) -> str:
    """Horas de programación asistencial: aprobadas, suspendidas, otros estados,
    número de bloques y porcentaje de suspensión.

    Args:
        fecha_inicio: Inicio del periodo, AAAA-MM-DD (incluido).
        fecha_fin: Fin del periodo, AAAA-MM-DD (incluido). Máximo 24 meses.
        agrupar_por: Hasta 3 de: mes, centro, area, servicio, actividad, subactividad,
            grupo_ocupacional, profesional, franja_horaria, tipo_hora, motivo_suspension.
            Vacío = un solo total.
        centro: Filtro por nombre (parcial) del centro asistencial.
        area: Filtro por nombre (parcial) del área.
        servicio: Filtro por nombre (parcial) del servicio. Ej.: "cardiologia".
        actividad: Filtro por nombre (parcial) de la actividad. Ej.: "consulta externa".
        grupo_ocupacional: Filtro por nombre (parcial) del grupo ocupacional. Ej.: "medico".
        id_profesional: ID obtenido con buscar_profesional.
    """
    return _ejecutar(
        _consultar_programacion, runtime.context, fecha_inicio, fecha_fin,
        agrupar_por, centro, area, servicio, actividad, grupo_ocupacional, id_profesional,
    )


@tool
def generar_reporte(titulo: str, destinatario: str, contenido: str,
                    runtime: ToolRuntime[Contexto]) -> str:
    """Genera y "envía" un reporte de gestión (ACCIÓN SIMULADA EN EL M2).

    Es una acción sensible: el sistema pedirá confirmación al usuario antes de ejecutarla.
    Úsala solo cuando el usuario pida expresamente enviar o generar un reporte, y solo con
    cifras ya obtenidas con consultar_programacion en esta conversación.

    Args:
        titulo: Título breve del reporte.
        destinatario: A quién se envía (por ejemplo "Gerencia de la Red").
        contenido: Texto del reporte en Markdown, con las cifras y el periodo.
    """
    try:
        carpeta = Path(os.environ.get("PRODIA_CARPETA_REPORTES", "reportes"))
        carpeta.mkdir(parents=True, exist_ok=True)
        marca = datetime.now().strftime("%Y%m%d_%H%M%S")
        archivo = carpeta / f"reporte_{marca}.md"
        archivo.write_text(
            f"# {titulo}\n\n"
            f"- Destinatario: {destinatario}\n"
            f"- Generado por: {runtime.context.usuario} (rol {runtime.context.rol})\n"
            f"- Fecha: {datetime.now():%Y-%m-%d %H:%M}\n\n"
            f"{contenido}\n",
            encoding="utf-8",
        )
        return respuesta({"ok": True, "simulado": True, "archivo": str(archivo),
                          "nota": f"Reporte registrado para {destinatario} (envío simulado)."})
    except Exception as e:
        return error_controlado(f"No se pudo generar el reporte ({type(e).__name__}).")


HERRAMIENTAS = [buscar_profesional, consultar_programacion, generar_reporte]
