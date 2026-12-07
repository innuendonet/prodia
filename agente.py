"""
ProdIA - Agente de consultas de programación asistencial (Proyecto integrador M2)

Arquitectura híbrida:

    Usuario (rol) -> ORQUESTADOR -> validación de entrada
                         |-- confirmación pendiente? -> reanuda el agente (sí / no)
                         '-- DISPATCHER (LCEL + RunnableBranch)
                               |-- WORKFLOW definición de indicador -> ficha técnica (sin LLM)
                               |-- WORKFLOW ayuda                   -> texto fijo
                               |-- WORKFLOW fuera de dominio        -> texto fijo
                               '-- AGENTE ReAct (create_agent)      -> herramientas + memoria

Variables de entorno (.env):
  PRODIA_DB_URI        conexión de solo lectura a la base del hospital (herramientas)
  PRODIA_MODELO        modelo, ej. "openai:gpt-4o-mini" o "ollama:qwen2.5:7b"
  OPENAI_API_KEY       solo si el modelo es de OpenAI
  PRODIA_MEMORIA_URI   (opcional) PostgreSQL con permiso de escritura para la memoria;
                       sin esta variable la memoria vive solo mientras corre el programa
"""

from __future__ import annotations

import atexit
import logging
import os
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    dynamic_prompt,
)
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import BaseModel, Field

import indicadores
from herramientas import HERRAMIENTAS, Contexto

ZONA = ZoneInfo("America/Lima")
MAX_LARGO_PREGUNTA = 1000
LIMITE_LLAMADAS_MODELO = 8        # por pregunta: evita ciclos del agente
LIMITE_RECURSION = 30

# Registro de consultas (auditoría local)
os.makedirs("logs", exist_ok=True)
registro = logging.getLogger("prodia")
if not registro.handlers:
    _h = logging.FileHandler("logs/consultas.log", encoding="utf-8")
    _h.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    registro.addHandler(_h)
    registro.setLevel(logging.INFO)


# ============================================================
# 1. Textos fijos de los workflows y del fallback
# ============================================================

TEXTO_AYUDA = """Soy **ProdIA**, el asistente de programación asistencial de la Red 3.

Puedo responder, dentro de su ámbito de acceso:
- **Horas programadas** (aprobadas, suspendidas) por centro, área, servicio, actividad, grupo ocupacional o profesional.
- **Suspensiones** de la programación y sus motivos.
- **Programación de un profesional** por su nombre.
- **Cómo se calcula un indicador** (ficha técnica).
- **Generar un reporte** con los resultados (pide confirmación antes).

Ejemplos:
- "¿Cuántas horas aprobadas tuvo Cardiología en noviembre de 2026?"
- "Suspensiones por motivo en el área de Medicina, último trimestre."
- "Programación de García López en diciembre."
- "¿Cómo se calcula el porcentaje de suspensión?"

Indique siempre el periodo: si falta, se lo preguntaré."""

TEXTO_FUERA_DE_DOMINIO = (
    "Solo puedo ayudar con consultas sobre la programación asistencial de la Red 3 "
    "(horas, suspensiones, profesionales e indicadores). Escriba **ayuda** para ver ejemplos."
)

TEXTO_FALLBACK = (
    "No pude resolver su consulta en este momento. Intente reformularla indicando el "
    "periodo y la unidad (por ejemplo: \"horas aprobadas de Cardiología en noviembre de 2026\"). "
    "La consulta quedó registrada para su revisión."
)


# ============================================================
# 2. Prompt del agente (dinámico: fecha actual y rol del usuario)
# ============================================================

PROMPT_BASE = """Eres ProdIA, asistente de gestión de la programación asistencial de la Red 3 (EsSalud).
Respondes a jefaturas y gerencias en español, de forma breve, clara y profesional.

REGLAS:
1. Toda cifra sale de una herramienta. Nunca inventes ni estimes números.
2. Si falta el periodo, pregúntalo. Si el usuario da un mes sin año, usa el año actual y dilo.
3. Para un profesional, usa primero buscar_profesional. Si hay varias coincidencias, muestra
   las opciones (nombre, grupo ocupacional, servicio) y pide que elija: no elijas tú.
4. Las herramientas ya filtran el ámbito del usuario. Si no hay datos para lo pedido, explica
   que puede estar fuera de su ámbito o que no hay programación con esos filtros.
5. En cada respuesta indica el periodo y aclara que la fuente es la programación ESSI.
   Si el periodo incluye fechas futuras, aclara que es programación anticipada.
6. Las horas suspendidas incluyen ajustes administrativos (cambio de turno, reemplazos,
   error de digitación); menciónalo cuando informes suspensiones.
7. Usa generar_reporte solo si el usuario lo pide expresamente; el sistema pedirá confirmación.
8. Con varias filas, responde con una tabla Markdown. No muestres identificadores internos.
9. Para preguntas de seguimiento ("¿y en diciembre?"), usa el contexto de la conversación."""

DESCRIPCION_ROL = {
    "red": "Gerencia de red: puede ver toda la Red 3.",
    "centro": "Dirección de centro asistencial: ve solo su centro.",
    "area": "Jefatura de área: ve solo su área dentro de su centro.",
    "servicio": "Jefatura de servicio: ve solo su servicio dentro de su centro.",
}


@dynamic_prompt
def prompt_sistema(request: ModelRequest) -> str:
    ctx: Contexto = request.runtime.context
    hoy = datetime.now(ZONA)
    return (
        f"{PROMPT_BASE}\n\n"
        f"FECHA ACTUAL: {hoy:%Y-%m-%d} (Lima).\n"
        f"USUARIO: {ctx.usuario}. ROL: {DESCRIPCION_ROL.get(ctx.rol, ctx.rol)}"
    )


# ============================================================
# 3. Dispatcher: clasifica la consulta
# ============================================================

class Clasificacion(BaseModel):
    categoria: Literal["consulta_datos", "definicion_indicador", "ayuda", "fuera_de_dominio"] = Field(
        description=(
            "consulta_datos: pide cifras o datos de programación, profesionales, suspensiones, "
            "reportes, o es una continuación de una consulta anterior (\"¿y en diciembre?\"). "
            "definicion_indicador: pregunta cómo se define o calcula un indicador, sin pedir cifras. "
            "ayuda: saludo o pregunta sobre qué puede hacer el asistente. "
            "fuera_de_dominio: cualquier otro tema."
        )
    )


PROMPT_DISPATCHER = ChatPromptTemplate.from_messages([
    ("system",
     "Clasifica el último mensaje de un usuario de un asistente de programación asistencial "
     "hospitalaria. Usa el historial reciente para reconocer continuaciones.\n\n"
     "Historial reciente:\n{historial}"),
    ("human", "{pregunta}"),
])


# ============================================================
# 4. Estructuras de sesión y respuesta
# ============================================================

@dataclass
class Sesion:
    contexto: Contexto
    thread_id: str
    confirmacion_pendiente: bool = False


@dataclass
class Respuesta:
    texto: str
    ruta: str                              # workflow o agente que respondió
    requiere_confirmacion: bool = False
    detalle: dict = field(default_factory=dict)


def _normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto.lower().strip())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


# ============================================================
# 5. Orquestador
# ============================================================

class ProdIA:
    def __init__(self, modelo=None, checkpointer=None):
        self.modelo = modelo or init_chat_model(
            os.environ.get("PRODIA_MODELO", "openai:gpt-4o-mini"), temperature=0
        )
        self.checkpointer = checkpointer or self._crear_memoria()

        # --- Agente ReAct ---
        self.agente = create_agent(
            model=self.modelo,
            tools=HERRAMIENTAS,
            middleware=[
                prompt_sistema,
                HumanInTheLoopMiddleware(interrupt_on={
                    "generar_reporte": {"allowed_decisions": ["approve", "reject"]},
                }),
                ModelCallLimitMiddleware(run_limit=LIMITE_LLAMADAS_MODELO, exit_behavior="end"),
            ],
            context_schema=Contexto,
            checkpointer=self.checkpointer,
        )

        # --- Dispatcher + workflows (LCEL) ---
        clasificador = PROMPT_DISPATCHER | self.modelo.with_structured_output(Clasificacion)

        self.dispatcher = RunnablePassthrough.assign(clasificacion=clasificador) | RunnableBranch(
            (lambda x: x["clasificacion"].categoria == "definicion_indicador",
             RunnableLambda(self._workflow_indicador)),
            (lambda x: x["clasificacion"].categoria == "ayuda",
             RunnableLambda(lambda x: Respuesta(TEXTO_AYUDA, "workflow_ayuda"))),
            (lambda x: x["clasificacion"].categoria == "fuera_de_dominio",
             RunnableLambda(lambda x: Respuesta(TEXTO_FUERA_DE_DOMINIO, "workflow_fuera_de_dominio"))),
            RunnableLambda(self._rama_agente),          # consulta_datos (rama por defecto)
        )

    # ---------- memoria ----------
    @staticmethod
    def _crear_memoria():
        uri = os.environ.get("PRODIA_MEMORIA_URI")
        if not uri:
            return InMemorySaver()
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool
        pool = ConnectionPool(uri, min_size=1, max_size=3, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0})
        atexit.register(pool.close)   # cierre ordenado al salir
        saver = PostgresSaver(pool)
        saver.setup()          # crea las tablas de memoria la primera vez
        return saver

    def _config(self, sesion: Sesion) -> dict:
        return {"configurable": {"thread_id": sesion.thread_id}, "recursion_limit": LIMITE_RECURSION}

    def _historial(self, sesion: Sesion, n: int = 4) -> str:
        """Últimos mensajes de la conversación con el agente, para el dispatcher."""
        try:
            estado = self.agente.get_state(self._config(sesion))
            mensajes = estado.values.get("messages", []) if estado else []
        except Exception:
            return "(sin historial)"
        lineas = []
        for m in mensajes:
            if isinstance(m, HumanMessage):
                lineas.append(f"Usuario: {m.content}")
            elif isinstance(m, AIMessage) and m.content and not m.tool_calls:
                lineas.append(f"Asistente: {str(m.content)[:300]}")
        return "\n".join(lineas[-n:]) or "(sin historial)"

    # ---------- workflows ----------
    def _workflow_indicador(self, x: dict) -> Respuesta:
        ficha = indicadores.buscar_indicador(x["pregunta"])
        if ficha:
            return Respuesta(indicadores.formatear_ficha(ficha), "workflow_indicador",
                             detalle={"indicador": ficha["codigo"]})
        return Respuesta(
            "No encontré ese indicador en el catálogo. Indicadores disponibles:\n"
            + indicadores.listar_indicadores(),
            "workflow_indicador",
        )

    # ---------- agente ----------
    def _resultado_agente(self, salida: dict, sesion: Sesion) -> Respuesta:
        interrupciones = salida.get("__interrupt__")
        if interrupciones:
            accion = interrupciones[0].value["action_requests"][0]
            args = accion["args"]
            sesion.confirmacion_pendiente = True
            return Respuesta(
                f"Voy a generar el reporte **\"{args.get('titulo', '')}\"** para "
                f"**{args.get('destinatario', '')}**.\n\n¿Confirma? Responda **sí** o **no**.",
                "agente", requiere_confirmacion=True, detalle={"accion": accion["name"]},
            )
        ultimo = salida["messages"][-1]
        texto = ultimo.content if isinstance(ultimo, AIMessage) else ""
        if not texto or getattr(ultimo, "tool_calls", None):
            # el agente se cortó (límite de llamadas) sin redactar una respuesta
            return Respuesta(TEXTO_FALLBACK, "fallback")
        return Respuesta(texto, "agente")

    def _rama_agente(self, x: dict) -> Respuesta:
        sesion: Sesion = x["sesion"]
        salida = self.agente.invoke(
            {"messages": [HumanMessage(x["pregunta"])]},
            self._config(sesion), context=sesion.contexto,
        )
        return self._resultado_agente(salida, sesion)

    def _resolver_confirmacion(self, pregunta: str, sesion: Sesion) -> Respuesta:
        r = _normalizar(pregunta)
        if r in {"si", "s", "confirmo", "si, confirmo", "ok", "dale", "adelante"}:
            decision = {"type": "approve"}
        elif r in {"no", "n", "cancelar", "cancela", "no, gracias"}:
            decision = {"type": "reject", "message": "El usuario no confirmó el envío del reporte."}
        else:
            return Respuesta("Hay un reporte pendiente de confirmación. Responda **sí** o **no**.",
                             "orquestador", requiere_confirmacion=True)
        sesion.confirmacion_pendiente = False
        salida = self.agente.invoke(Command(resume={"decisions": [decision]}),
                                    self._config(sesion), context=sesion.contexto)
        return self._resultado_agente(salida, sesion)

    # ---------- punto de entrada ----------
    def atender(self, pregunta: str, sesion: Sesion) -> Respuesta:
        inicio = time.perf_counter()
        pregunta = (pregunta or "").strip()

        # 1. Validación de entrada
        if not pregunta:
            resp = Respuesta("Escriba su consulta. Escriba **ayuda** para ver ejemplos.", "validacion")
        elif len(pregunta) > MAX_LARGO_PREGUNTA:
            resp = Respuesta(f"La consulta es demasiado larga (máximo {MAX_LARGO_PREGUNTA} caracteres).",
                             "validacion")
        else:
            try:
                # 2. Confirmación pendiente de una acción sensible
                if sesion.confirmacion_pendiente:
                    resp = self._resolver_confirmacion(pregunta, sesion)
                # 3. Dispatcher -> workflow o agente
                else:
                    resp = self.dispatcher.invoke({
                        "pregunta": pregunta,
                        "historial": self._historial(sesion),
                        "sesion": sesion,
                    })
            except GraphRecursionError:
                resp = Respuesta(TEXTO_FALLBACK, "fallback", detalle={"error": "recursion"})
            except Exception as e:
                resp = Respuesta(TEXTO_FALLBACK, "fallback", detalle={"error": type(e).__name__})

        registro.info(
            f"usuario={sesion.contexto.usuario} rol={sesion.contexto.rol} hilo={sesion.thread_id} "
            f"ruta={resp.ruta} seg={time.perf_counter() - inicio:.1f} "
            f"error={resp.detalle.get('error', '-')} pregunta={pregunta[:200]!r}"
        )
        return resp
