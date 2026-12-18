"""Evalúa los modelos PPO con los escenarios del YAML."""

import json
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import algoritmo2.ppo.algoritmo as algoritmo
import algoritmo2.ppo.curriculo as curriculo
import comun.experimentos as exp


def cargar_modelo(ruta):
    """Reconstruye la red de PPO y carga los pesos del modelo guardado."""
    pesos = torch.load(ruta, map_location="cpu", weights_only=True)
    # Los pesos guardados indican el ancho de la red y si utiliza la observación relativa.
    modelo = algoritmo.ActorCritico(
        ancho=pesos["actor.0.weight"].shape[0],
        relativo="observacion_relativa" in pesos,
    )
    modelo.load_state_dict(pesos)
    return modelo.eval()


def evaluar_modelo(modelo, semillas, giro=None, *, vista=None):
    """Evalúa un modelo entrenado o un agente aleatorio en los escenarios indicados."""
    render = vista is not None and vista.activa
    with algoritmo.crear_entorno("rgb_array" if render else None, offscreen_rendering=render) as env:
        # En las pruebas de giro podemos iniciar el coche cerca de la plaza con un ángulo máximo fijo.
        entorno = curriculo.AparcamientoGradual(env, giros=(giro,)) if giro is not None else env
        return algoritmo.evaluar(entorno, modelo, semillas, vista=vista)


def main():
    """Carga los ajustes del YAML y evalúa los modelos PPO."""
    carpeta, config = exp.cargar_experimento(__file__)
    prueba = config["test"]
    seleccion = exp.validar_seleccion(prueba.get("ver_episodios", False))

    giro = prueba.get("giro_inicial")
    if giro is not None and not 0 < giro <= 180:
        raise ValueError("El giro inicial debe estar entre 0 y 180 grados, sin incluir 0.")
    # Todos los modelos se prueban en los mismos escenarios del YAML.
    semillas = exp.escenarios(prueba)
    salida = carpeta / config["entrenamiento"]["salida"]
    # Podemos probar un modelo concreto o todos los mejores modelos del entrenamiento.
    if prueba["modelo"] is not None:
        ruta = carpeta / prueba["modelo"]
        modelos = [{"semilla": None, "modelo": ruta.name}]
        salida = ruta.parent
        destino = salida / f"evaluacion_{ruta.stem}.json"
    else:
        resumen = salida / "entrenamiento.json"
        if not resumen.is_file():
            raise SystemExit(f"Completa ppo_train.py primero: {salida}")
        entrenamiento = json.loads(resumen.read_text(encoding="utf-8"))
        modelos = entrenamiento.get("entrenamientos")
        if modelos is None:
            # Los entrenamientos antiguos guardaban los mejores modelos con otro nombre.
            modelos = [{"semilla": semilla, "modelo": f"ppo_semilla{semilla}_mejor.pt"}
                       for semilla in exp.semillas_entrenamiento(config)]
        destino = salida / "evaluacion.json"

    if prueba.get("informe"):
        destino = carpeta / prueba["informe"]
    elif giro is not None:
        destino = destino.with_stem(f"{destino.stem}_giro{giro:g}")

    torch.set_num_threads(1)
    vista = exp.VistaEvaluacion(seleccion == "en_directo")
    redes = []
    resultados = []
    for datos in modelos:
        ruta = salida / datos["modelo"]
        if not ruta.is_file():
            raise ValueError(f"Falta el modelo {ruta}. Entrena primero o indica su ruta en test.modelo.")
        red = cargar_modelo(ruta)
        redes.append(red)
        # Guardamos los resultados del test y la mejor validación de cada modelo.
        resultados.append({"semilla": datos["semilla"], "modelo": datos["modelo"],
                           "validacion_mejor": datos.get("validacion_mejor"),
                           **evaluar_modelo(red, semillas, giro, vista=vista)})

    # Comparamos los modelos con un agente aleatorio probado en esos mismos escenarios.
    metadatos = {"giro_maximo_grados": giro} if giro is not None else None
    exp.guardar_evaluacion(destino, "PPO", semillas, evaluar_modelo(None, semillas, giro),
                       resultados, resumen_terminal=True, metadatos=metadatos)

    def reproducir(indice, semilla, *, aparco=False):
        """Vuelve a ejecutar un episodio del modelo y la semilla indicados."""
        datos = modelos[indice]
        nombre = datos["modelo"] if datos["semilla"] is None else f"semilla {datos['semilla']}"
        resultado = " | aparcó" if aparco else ""
        print(f"Abriendo episodio 2D | modelo {nombre} | escenario {semilla}{resultado}", flush=True)
        evaluar_modelo(redes[indice], [semilla], giro, vista=exp.VistaEvaluacion(True))

    exp.reproducir_resultados(seleccion, resultados, reproducir)


if __name__ == "__main__":
    main()
