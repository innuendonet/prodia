"""
ProdIA - interfaz de consola.

Uso:
    python app_consola.py                       # pregunta el rol al iniciar
    python app_consola.py --rol red
    python app_consola.py --rol servicio --cas 12 --servicio 45 --usuario jefe_cardio

En el M2 el rol se simula con estos parámetros (no hay inicio de sesión real).
Escriba "salir" para terminar y "nuevo" para empezar una conversación nueva.
"""
import argparse
import uuid

from dotenv import load_dotenv

load_dotenv(override=True)

from agente import ProdIA, Sesion  # noqa: E402  (después de cargar el .env)
from herramientas import Contexto  # noqa: E402


def pedir_entero(texto: str) -> int:
    while True:
        valor = input(texto).strip()
        if valor.isdigit():
            return int(valor)
        print("  Ingrese un número.")


def crear_contexto(args) -> Contexto:
    rol = args.rol
    if not rol:
        print("Roles: red | centro | area | servicio")
        rol = input("Rol: ").strip().lower() or "red"
    cas = args.cas
    if rol in {"centro", "area", "servicio"} and cas is None:
        cas = pedir_entero("id_cas del centro: ")
    area = args.area
    if rol == "area" and area is None:
        area = pedir_entero("id_area: ")
    servicio = args.servicio
    if rol == "servicio" and servicio is None:
        servicio = pedir_entero("id_servic: ")
    return Contexto(usuario=args.usuario, rol=rol, id_cas=cas, id_area=area, id_servic=servicio)


def main():
    p = argparse.ArgumentParser(description="ProdIA - consola")
    p.add_argument("--rol", choices=["red", "centro", "area", "servicio"])
    p.add_argument("--cas", type=int)
    p.add_argument("--area", type=int)
    p.add_argument("--servicio", type=int)
    p.add_argument("--usuario", default="usuario_demo")
    args = p.parse_args()

    contexto = crear_contexto(args)
    asistente = ProdIA()
    sesion = Sesion(contexto=contexto, thread_id=f"{contexto.usuario}-{uuid.uuid4().hex[:8]}")

    print(f"\nProdIA listo · rol: {contexto.rol} · escriba 'ayuda', 'nuevo' o 'salir'\n")
    while True:
        try:
            pregunta = input("Usted > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if pregunta.lower() == "salir":
            break
        if pregunta.lower() == "nuevo":
            sesion = Sesion(contexto=contexto, thread_id=f"{contexto.usuario}-{uuid.uuid4().hex[:8]}")
            print("(conversación nueva)\n")
            continue
        r = asistente.atender(pregunta, sesion)
        print(f"\nProdIA [{r.ruta}] > {r.texto}\n")


if __name__ == "__main__":
    main()
