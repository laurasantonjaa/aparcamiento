"""Entrena SAC desde pesos aleatorios en parking-v0."""

import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comun.experimentos as exp
import comun.graficas as graf
import comun.terminal_entrenamiento as terminal
import algoritmo3.sac.algoritmo as algoritmo


def entrenar(config, semilla, informe, ruta_modelo, progreso):
    """Entrena SAC para una semilla y guarda el mejor actor en validación y el actor final."""
    entrenamiento = config["entrenamiento"]
    validacion_config = config["validacion"]
    pasos = entrenamiento["pasos"]
    arranque = entrenamiento["arranque_aleatorio"]
    semillas = exp.escenarios(validacion_config)
    parametros_sac = config["sac"]
    metas_her = config["her"]["metas_por_original"]
    rng = np.random.default_rng(semilla)
    mejor = None
    validaciones = informe["validaciones"]
    # Usamos un entorno para entrenar y otro para validar sin interrumpir el intento del entrenamiento.
    with algoritmo.crear_entorno() as env, algoritmo.crear_entorno() as validacion:
        obs, _ = env.reset(seed=semilla)
        # Conservamos el espacio de acciones inicial con su semilla para el arranque aleatorio.
        # El simulador crea un espacio nuevo con cada reset.
        espacio_arranque = env.action_space
        espacio_arranque.seed(semilla)
        estado = algoritmo.codificar(obs)
        acciones = env.action_space.shape[0]
        agente = algoritmo.SAC(estado.size, acciones, parametros_sac["capas"],
                     tasa=parametros_sac["tasa"], gamma=parametros_sac["gamma"],
                     tau=parametros_sac["tau"], alfa_inicial=parametros_sac["alfa_inicial"])
        # La memoria tiene espacio para guardar una experiencia por cada paso de entrenamiento.
        memoria = algoritmo.Memoria(pasos, estado.size, acciones, env, rng)

        def validar(paso):
            """Prueba el actor actual en los escenarios de validación y guarda las métricas."""
            resumen = algoritmo.resumir(algoritmo.evaluar_modelo(validacion, agente.actor, semillas))
            punto = {"paso": paso, **resumen}
            validaciones.append(punto)
            progreso.validar(punto, len(semillas))
            return punto

        # Evaluamos el actor antes de que haya aprendido para tener un punto de partida.
        validar(0)
        retorno = 0.0
        duracion = 0
        exitos = episodios = 0
        for paso in range(1, pasos + 1):
            # Durante el arranque recogemos experiencias al azar. Después muestreamos acciones del actor.
            accion = (espacio_arranque.sample() if paso <= arranque
                      else agente.actor.predict(obs, deterministic=False)[0])
            siguiente_obs, recompensa, terminado, truncado, info = env.step(accion)
            siguiente = algoritmo.codificar(siguiente_obs)
            choque = bool(info["crashed"])
            # Guardamos la experiencia junto con el choque y el fin del episodio para poder aplicar HER.
            memoria.guardar(estado, accion, recompensa, siguiente, terminado, truncado, choque)
            retorno += float(recompensa)
            duracion += 1
            # Después del arranque hacemos una actualización de SAC por cada paso del simulador.
            if paso > arranque:
                perdida_q, perdida_actor, alfa = agente.actualizar(
                    memoria.muestrear(parametros_sac["batch_size"], metas_her)
                )
            if terminado or truncado:
                # Contamos como éxito un aparcamiento sin choque y preparamos el siguiente intento.
                exito = bool(info["is_success"]) and not choque
                exitos += exito
                episodios += 1
                informe["entrenamiento"].append({
                    "paso": paso, "duracion": duracion, "retorno": retorno,
                    "exito": exito, "choque": choque,
                })
                retorno, duracion = 0.0, 0
                siguiente_obs, _ = env.reset()
                siguiente = algoritmo.codificar(siguiente_obs)
            obs, estado = siguiente_obs, siguiente

            toca_validar = paso % validacion_config["cada_pasos"] == 0 or paso == pasos
            if paso == 1 or paso % 1000 == 0 or toca_validar:
                progreso.actualizar(paso, exitos, episodios, toca_validar)
            if toca_validar:
                punto = validar(paso)
                # Entre los actores que ya han aprendido, priorizamos más éxitos, menos choques y mayor retorno.
                if paso > arranque and (mejor is None or exp.puntuacion_validacion(punto) > exp.puntuacion_validacion(mejor)):
                    mejor = punto
                    informe["paso_mejor"] = paso
                    informe["validacion_mejor"] = punto
                    torch.save(agente.actor.state_dict(), ruta_modelo)

    # Comprobamos los últimos valores de las pérdidas y alfa antes de guardar el actor final.
    if not all(math.isfinite(float(valor)) for valor in (perdida_q, perdida_actor, alfa)):
        raise RuntimeError("La actualización de SAC produjo un valor no finito.")
    torch.save(agente.actor.state_dict(), ruta_modelo.with_name("modelo_final.pt"))
    informe["alfa_final"] = float(alfa)


def main():
    """Carga la configuración y entrena una red independiente por semilla."""
    # Cargamos los ajustes del YAML.
    carpeta_algoritmo, config = exp.cargar_experimento(__file__)
    entrenamiento = config["entrenamiento"]
    validacion = config["validacion"]
    semillas = exp.semillas_entrenamiento(config)
    arranque = entrenamiento["arranque_aleatorio"]
    metas_her = config["her"]["metas_por_original"]
    # Comprobamos los ajustes antes de empezar a entrenar.
    if not 0 <= arranque < entrenamiento["pasos"] or validacion["cada_pasos"] < 1:
        raise ValueError("Revisa los pasos, el arranque aleatorio y el intervalo de validacion.")
    semillas_validacion = exp.escenarios(validacion)
    sac = config["sac"]
    if not sac["capas"] or min(sac["capas"]) < 1 or sac["batch_size"] < 1:
        raise ValueError("Usa capas de ancho positivo y un minilote de al menos una transicion.")
    if not (0 <= sac["gamma"] <= 1 and 0 < sac["tau"] <= 1
            and sac["tasa"] > 0 and sac["alfa_inicial"] > 0):
        raise ValueError("Revisa gamma, tau, tasa y alfa_inicial.")
    if not isinstance(metas_her, int) or metas_her < 0:
        raise ValueError("metas_por_original debe ser un entero no negativo.")

    salida = carpeta_algoritmo / entrenamiento["salida"]
    exp.preparar_salida(salida)

    torch.set_num_threads(1)
    curvas = {}
    nombre = "SAC propio + HER" if metas_her else "SAC propio"
    inicio = perf_counter()
    red = "×".join(map(str, sac["capas"]))
    terminal.mostrar_inicio(nombre, semillas, entrenamiento["pasos"],
                   f"gamma {sac['gamma']:g} | red {red} | lote {sac['batch_size']} "
                   f"| alfa inicial {sac['alfa_inicial']:g} | HER {metas_her} metas por original")
    entrenamientos = []
    for indice, semilla in enumerate(semillas, 1):
        carpeta = salida / f"semilla_{semilla}"
        carpeta.mkdir()
        progreso = terminal.Progreso(semilla, indice, len(semillas), entrenamiento["pasos"])
        informe = entrenar_semilla(config, semilla, carpeta, progreso)
        entrenamientos.append({
            "semilla": semilla, "modelo": f"semilla_{semilla}/modelo_mejor.pt",
            "modelo_final": f"semilla_{semilla}/modelo_final.pt",
            "validacion_mejor": informe["validacion_mejor"],
        })
        historial = [
            {campo: punto[campo] for campo in ("paso", "retorno_medio", "exitos", "choques")}
            for punto in informe["validaciones"]
        ]
        nombre_curva = f"Semilla {semilla}"
        curvas[nombre_curva] = historial
        graf.guardar_aprendizaje(salida / f"aprendizaje_sac_semilla{semilla}", nombre,
                           {nombre_curva: historial}, semillas_validacion)
    algoritmo.guardar_json(salida / "entrenamiento.json", {
        "configuracion": config, "semillas": semillas, "entrenamientos": entrenamientos,
    })
    terminal.mostrar_fin(nombre, len(semillas), inicio)
    graf.guardar_aprendizaje(salida / "aprendizaje_sac", nombre, curvas, semillas_validacion, conjunta=True)


def entrenar_semilla(config, semilla, salida, progreso):
    """Fija la semilla, prepara el informe y ejecuta el entrenamiento de una red."""
    # Fijamos la semilla de PyTorch para los pesos iniciales y las acciones que muestrea el actor.
    torch.manual_seed(semilla)
    entrenamiento = config["entrenamiento"]
    validacion = config["validacion"]
    sac = config["sac"]
    metas_her = config["her"]["metas_por_original"]
    arranque = entrenamiento["arranque_aleatorio"]
    informe = {
        "algoritmo": "SAC propio + HER" if metas_her else "SAC propio",
        "semilla": semilla, "pasos": entrenamiento["pasos"], "dispositivo": "cpu",
        **sac, "arranque_aleatorio": arranque, "validar_cada": validacion["cada_pasos"],
        "configuracion": config, "validaciones": [], "entrenamiento": [],
    }
    ruta_modelo = salida / "modelo_mejor.pt"
    entrenar(config, semilla, informe, ruta_modelo, progreso)
    informe["segundos"] = progreso.segundos()
    algoritmo.guardar_json(salida / "entrenamiento.json", informe)
    progreso.terminar()
    print(f"Mejor modelo guardado | paso {informe['paso_mejor']} | {ruta_modelo}")
    return informe


if __name__ == "__main__":
    main()
