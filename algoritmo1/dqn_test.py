"""Evalúa los modelos DQN con los escenarios del YAML."""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import algoritmo1.dqn.algoritmo as algoritmo
import comun.experimentos as exp


def main():

    # Cargamos el YAML
    carpeta, config = exp.cargar_experimento(__file__)
    prueba = config["test"]
    seleccion = exp.validar_seleccion(prueba["ver_episodios"])
    # Generamos los escenarios de prueba y la ruta de salida.
    semillas = exp.escenarios(prueba)
    salida = carpeta / config["entrenamiento"]["salida"]

    # Decidimos qué modelos evaluar y dónde guardar los resultados.
    if prueba["modelo"] is not None:
        ruta = carpeta / prueba["modelo"]
        modelos = [{"semilla": None, "modelo": ruta.name}]
        salida = ruta.parent
        destino = salida / f"evaluacion_{ruta.stem}.json"
    elif (salida / "entrenamiento.json").is_file():
        entrenamiento = json.loads((salida / "entrenamiento.json").read_text(encoding="utf-8"))
        modelos = entrenamiento["entrenamientos"]
        destino = salida / "evaluacion.json"
    else:
        raise SystemExit(f"No se encontró {salida / 'entrenamiento.json'}. Ejecuta dqn_train.py primero.")

    torch.set_num_threads(1)
    # Activamos la visualización si se ha pedido.
    vista = exp.VistaEvaluacion(seleccion == "en_directo")
    penalizacion = prueba["penalizacion_choque"]
    redes = []
    resultados = []

    # Resumimos los resultados de una política.
    def medir(politica, *, relativo=False, vista=None, diagnostico=False):
        """Mide el retorno medio y el número de éxitos y choques de la política en los escenarios."""
        episodios = algoritmo.evaluar(politica, semillas, diagnostico=diagnostico, estado_relativo=relativo,
                            detalle=True, penalizacion_choque=penalizacion, vista=vista)
        return {"episodios": episodios,
                "retorno_medio": float(np.mean([ep["retorno"] for ep in episodios])),
                "exitos": sum(ep["exito"] for ep in episodios),
                "choques": sum(ep["choque"] for ep in episodios)}

    # Cargamos los modelos.
    for datos in modelos:
        ruta = salida / datos["modelo"]
        if not ruta.is_file():
            raise ValueError(f"Falta el modelo {ruta}. Entrena primero o indica su ruta.")
        pesos = torch.load(ruta, map_location="cpu", weights_only=True)
        # Creamos la red y cargamos los pesos.
        red = algoritmo.crear_red(pesos["num_entradas"], pesos["num_acciones"], pesos["capas_intermedias"])
        red.load_state_dict(pesos["pesos"])
        relativo = pesos.get("estado_relativo", False)
        # Ponemos la red en modo evaluación
        redes.append((red.eval(), relativo))
        # Guardamos los resultados.
        resultados.append({"semilla": datos["semilla"], "modelo": datos["modelo"],
                           "validacion_mejor": datos.get("validacion_mejor"),
                           **medir(partial(algoritmo.politica_dqn, red), relativo=relativo, vista=vista,
                                   diagnostico=prueba.get("diagnostico", False))})

    # Recibe los resultados de todos los modelos y los de la política aleatoria
    exp.guardar_evaluacion(destino, "DQN", semillas, medir(algoritmo.politica_aleatoria), resultados, resumen_terminal=True)

    def reproducir(indice, semilla, *, aparco=False):
        """Reproduce un episodio de un modelo en un escenario."""
        datos = modelos[indice]
        nombre = datos["modelo"] if datos["semilla"] is None else f"semilla {datos['semilla']}"
        resultado = " | aparcó" if aparco else ""
        print(f"Abriendo episodio 2D | modelo {nombre} | escenario {semilla}{resultado}", flush=True)
        red, relativo = redes[indice]
        algoritmo.mostrar_episodio(red, semilla, estado_relativo=relativo, penalizacion_choque=penalizacion)

    # Mostramos los episodios durante el test si así se indicó.
    exp.reproducir_resultados(seleccion, resultados, reproducir)


if __name__ == "__main__":
    main()
