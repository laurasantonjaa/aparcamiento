"""Entrena y evalúa SAC desde pesos aleatorios en parking-v0."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algoritmo3.sac.algoritmo import crear_entorno, evaluar_modelo
from algoritmo3.sac.propio import Memoria, SAC, codificar
from graficas import guardar_grafica_test


SEMILLAS_VALIDACION = range(3000, 3010)
SEMILLAS_TEST = range(4000, 4020)
CAPAS = (128, 128, 128)
BATCH_SIZE = 128
ARRANQUE_ALEATORIO = 500
TASA = 0.001
GAMMA = 0.98
TAU = 0.01
ALFA_INICIAL = 0.01


class Aleatorio:
    """Referencia uniforme con aceleración y dirección continuas."""

    def __init__(self, espacio):
        self.espacio = espacio
        self.espacio.seed(17)

    def predict(self, obs, deterministic=True):
        return self.espacio.sample(), None


def resumir(episodios):
    retornos = [ep["retorno"] for ep in episodios]
    return {
        "exitos": sum(ep["exito"] for ep in episodios),
        "choques": sum(ep["choque"] for ep in episodios),
        "agotados": sum(not (ep["exito"] or ep["choque"]) for ep in episodios),
        "retorno_medio": float(np.mean(retornos)),
        "retorno_desviacion": float(np.std(retornos)),
        "episodios": episodios,
    }


def guardar_json(ruta, datos):
    ruta.write_text(json.dumps(datos, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def entrenar(args, informe, ruta_modelo):
    rng = np.random.default_rng(args.semilla)
    mejor = None
    validaciones = informe["validaciones"]
    with crear_entorno() as env, crear_entorno() as validacion:
        env.action_space.seed(args.semilla)
        obs, _ = env.reset(seed=args.semilla)
        estado = codificar(obs)
        acciones = env.action_space.shape[0]
        agente = SAC(estado.size, acciones, CAPAS, tasa=TASA, gamma=GAMMA, tau=TAU,
                     alfa_inicial=ALFA_INICIAL)
        memoria = Memoria(args.pasos, estado.size, acciones, env, rng)

        def validar(paso):
            resumen = resumir(evaluar_modelo(validacion, agente.actor, SEMILLAS_VALIDACION))
            validaciones.append({"paso": paso, **resumen})
            print(f"Validación {paso}/{args.pasos} | aparcamientos {resumen['exitos']}/10 "
                  f"| choques {resumen['choques']} | retorno {resumen['retorno_medio']:.2f}", flush=True)
            return (resumen["exitos"], -resumen["choques"], resumen["retorno_medio"])

        validar(0)
        retorno = 0.0
        duracion = 0
        for paso in range(1, args.pasos + 1):
            accion = (env.action_space.sample() if paso <= ARRANQUE_ALEATORIO
                      else agente.actor.predict(obs, deterministic=False)[0])
            siguiente_obs, recompensa, terminado, truncado, info = env.step(accion)
            siguiente = codificar(siguiente_obs)
            choque = bool(info["crashed"])
            memoria.guardar(estado, accion, recompensa, siguiente, terminado, truncado, choque)
            retorno += float(recompensa)
            duracion += 1
            if paso > ARRANQUE_ALEATORIO:
                perdida_q, perdida_actor, alfa = agente.actualizar(
                    memoria.muestrear(BATCH_SIZE, not args.sin_her)
                )
            if terminado or truncado:
                informe["entrenamiento"].append({
                    "paso": paso, "duracion": duracion, "retorno": retorno,
                    "exito": bool(info["is_success"]) and not choque, "choque": choque,
                })
                retorno, duracion = 0.0, 0
                siguiente_obs, _ = env.reset()
                siguiente = codificar(siguiente_obs)
            obs, estado = siguiente_obs, siguiente

            if paso % 1000 == 0:
                print(f"Entrenamiento {paso}/{args.pasos} | alfa {float(alfa):.4f}", flush=True)
            if paso % args.validar_cada == 0 or paso == args.pasos:
                puntuacion = validar(paso)
                if paso > ARRANQUE_ALEATORIO and (mejor is None or puntuacion > mejor):
                    mejor = puntuacion
                    informe["paso_mejor"] = paso
                    torch.save(agente.actor.state_dict(), ruta_modelo)

    if not all(math.isfinite(float(valor)) for valor in (perdida_q, perdida_actor, alfa)):
        raise RuntimeError("La actualización de SAC produjo un valor no finito.")
    agente.actor.load_state_dict(torch.load(ruta_modelo, map_location="cpu", weights_only=True))
    return agente.actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasos", type=int, default=40_000)
    parser.add_argument("--semilla", type=int, default=17)
    parser.add_argument("--validar-cada", type=int, default=10_000)
    parser.add_argument("--sin-her", action="store_true", help="Usa solo las metas originales.")
    parser.add_argument("--salida", type=Path, required=True, help="Carpeta nueva para la ejecución.")
    args = parser.parse_args()
    if args.pasos <= ARRANQUE_ALEATORIO or args.validar_cada < 1:
        parser.error(f"Usa más de {ARRANQUE_ALEATORIO} pasos y un intervalo de validación positivo.")
    if not 0 <= args.semilla < 2**32:
        parser.error("La semilla debe estar entre 0 y 4294967295.")
    try:
        args.salida.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("Elige una carpeta nueva para conservar los resultados anteriores.")

    torch.manual_seed(args.semilla)
    torch.set_num_threads(1)
    nombre = "SAC propio" if args.sin_her else "SAC propio + HER"
    informe = {
        "algoritmo": nombre, "semilla": args.semilla, "pasos": args.pasos, "dispositivo": "cpu",
        "capas": CAPAS, "batch_size": BATCH_SIZE, "tasa": TASA, "gamma": GAMMA, "tau": TAU,
        "alfa_inicial": ALFA_INICIAL, "arranque_aleatorio": ARRANQUE_ALEATORIO,
        "validar_cada": args.validar_cada, "validaciones": [], "entrenamiento": [],
    }
    inicio = perf_counter()
    ruta_modelo = args.salida / "actor_mejor.pt"
    actor = entrenar(args, informe, ruta_modelo)
    informe["segundos"] = perf_counter() - inicio
    guardar_json(args.salida / "entrenamiento.json", informe)

    with crear_entorno() as env:
        aleatorio = resumir(evaluar_modelo(env, Aleatorio(env.action_space), SEMILLAS_TEST))
        sac = resumir(evaluar_modelo(env, actor, SEMILLAS_TEST))
    guardar_json(args.salida / "evaluacion.json", {
        "modelo": ruta_modelo.name, "paso_modelo": informe["paso_mejor"],
        "aleatorio": aleatorio, "sac": sac,
    })
    guardar_grafica_test(args.salida / "evaluacion.png", nombre, SEMILLAS_TEST, {
        "Aleatorio": [ep["retorno"] for ep in aleatorio["episodios"]],
        nombre: [ep["retorno"] for ep in sac["episodios"]],
    })
    for etiqueta, resumen in (("Aleatorio", aleatorio), (nombre, sac)):
        print(f"{etiqueta} | aparcamientos {resumen['exitos']}/20 | choques {resumen['choques']} "
              f"| retorno {resumen['retorno_medio']:.2f}", flush=True)


if __name__ == "__main__":
    main()
