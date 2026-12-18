"""Evalúa los actores de SAC propio con los escenarios del YAML."""

import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import algoritmo3.sac.algoritmo as algoritmo
import comun.experimentos as exp


class Aleatorio:
    """Agente de referencia que elige al azar la aceleración y la dirección."""

    def __init__(self, espacio):
        """Guarda el espacio de acciones del que se sacarán las acciones aleatorias."""
        self.espacio = espacio

    def predict(self, obs, deterministic=True):
        """Muestrea al azar una acción del espacio continuo."""
        return self.espacio.sample(), None


def cargar_actor(ruta_modelo, capas_yaml, semilla):
    """Reconstruye el actor de SAC con la arquitectura y los pesos guardados."""
    if not ruta_modelo.is_file():
        raise SystemExit(f"Falta {ruta_modelo}. Ejecuta sac_train.py o indica un actor guardado en test.modelo.")

    ruta_entrenamiento = ruta_modelo.with_name("entrenamiento.json")
    informe = (json.loads(ruta_entrenamiento.read_text(encoding="utf-8"))
               if ruta_entrenamiento.is_file() else {})
    # Usamos las capas del informe del modelo o, si no están guardadas, las del YAML.
    capas = informe.get("capas", capas_yaml)
    with algoritmo.crear_entorno() as env:
        obs, _ = env.reset(seed=semilla)
        # Consultamos el tamaño de la observación y el número de mandos para reconstruir el actor.
        actor = algoritmo.Actor(algoritmo.codificar(obs).size, env.action_space.shape[0], capas)
    actor.load_state_dict(torch.load(ruta_modelo, map_location="cpu", weights_only=True))
    return actor.eval(), informe


def main():
    """Evalúa los actores entrenados y los compara con un agente continuo aleatorio."""
    # Leemos los ajustes del test del YAML y comprobamos la opción de visualización.
    carpeta, config = exp.cargar_experimento(__file__)
    prueba = config["test"]
    seleccion = exp.validar_seleccion(prueba.get("ver_episodios", False))
    semillas = exp.escenarios(prueba)
    salida = carpeta / config["entrenamiento"]["salida"]
    # Podemos probar un solo actor o todos los que se guardaron durante el entrenamiento.
    if prueba["modelo"] is not None:
        ruta = carpeta / prueba["modelo"]
        modelos = [{"semilla": None, "modelo": ruta.name}]
        salida = ruta.parent
        destino = salida / f"evaluacion_{ruta.stem}.json"
    else:
        ruta_historial = salida / "entrenamiento.json"
        if not ruta_historial.is_file():
            raise SystemExit(f"Completa sac_train.py primero: {salida}")
        historial = json.loads(ruta_historial.read_text(encoding="utf-8"))
        modelos = historial.get("entrenamientos")
        if modelos is None:
            # Los entrenamientos antiguos guardaban los actores con otro nombre.
            modelos = [{"semilla": semilla, "modelo": f"semilla_{semilla}/actor_mejor.pt"}
                       for semilla in exp.semillas_entrenamiento(config)]
        destino = salida / "evaluacion.json"

    if prueba.get("informe"):
        destino = carpeta / prueba["informe"]

    torch.set_num_threads(1)
    vista = exp.VistaEvaluacion(seleccion == "en_directo")
    actores = []
    resultados = []
    with algoritmo.crear_entorno() as env:
        semilla_aleatorio = prueba["semilla_aleatorio"]
        referencia = Aleatorio(env.action_space)
        sembrar = referencia.espacio.seed
        # Si se fija una semilla, usamos una única secuencia aleatoria para todos los intentos.
        # En caso contrario, usamos la semilla de cada escenario para generar las acciones al azar.
        if semilla_aleatorio is not None:
            sembrar(semilla_aleatorio)
        aleatorio = algoritmo.resumir(algoritmo.evaluar_modelo(
            env, referencia, semillas, al_reiniciar=sembrar if semilla_aleatorio is None else None,
        ))
    nombre = "SAC"
    for datos in modelos:
        actor, informe = cargar_actor(salida / datos["modelo"], config["sac"]["capas"], semillas.start)
        actores.append(actor)
        nombre = informe.get("algoritmo", nombre)
        mejor = datos.get("validacion_mejor")
        if mejor is None and prueba["modelo"] is None:
            # Recuperamos la mejor validación de los informes antiguos si hace falta.
            mejor = next((punto for punto in informe.get("validaciones", [])
                          if punto["paso"] == informe.get("paso_mejor")), None)
        render = vista.activa
        with algoritmo.crear_entorno("rgb_array" if render else None, offscreen_rendering=render) as env:
            # Los actores usan las acciones deterministas y se prueban en los mismos escenarios.
            episodios = algoritmo.evaluar_modelo(env, actor, semillas, vista=vista)
        resultados.append({"semilla": datos["semilla"], "modelo": datos["modelo"],
                           "validacion_mejor": mejor, **algoritmo.resumir(episodios)})

    exp.guardar_evaluacion(destino, nombre, semillas, aleatorio, resultados, resumen_terminal=True)

    def reproducir(indice, semilla, *, aparco=False):
        """Vuelve a ejecutar un episodio con el actor y la semilla indicados."""
        datos = modelos[indice]
        etiqueta = datos["modelo"] if datos["semilla"] is None else f"semilla {datos['semilla']}"
        resultado = " | aparcó" if aparco else ""
        print(f"Abriendo episodio 2D | modelo {etiqueta} | escenario {semilla}{resultado}", flush=True)
        with algoritmo.crear_entorno("rgb_array", offscreen_rendering=True) as env:
            algoritmo.evaluar_modelo(env, actores[indice], [semilla], vista=exp.VistaEvaluacion(True))

    exp.reproducir_resultados(seleccion, resultados, reproducir)


if __name__ == "__main__":
    main()
