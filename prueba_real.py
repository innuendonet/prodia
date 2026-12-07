"""Prueba rápida contra la base real del hospital (no modifica nada: conexión de solo lectura)."""
import json
from dotenv import load_dotenv
load_dotenv(override=True)
import herramientas as h

ctx = h.Contexto(usuario="prueba", rol="red")   # cambia el rol para probar otros ámbitos

print(json.dumps(h._consultar_programacion(ctx, "2026-11-01", "2026-11-30",
                                           agrupar_por=["area"]), ensure_ascii=False,
                 default=h._a_json, indent=2)[:3000])
print(h.respuesta(h._buscar_profesional(ctx, "GARCIA"))[:1500])   # cambia por un apellido real
