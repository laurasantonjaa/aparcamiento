"""Entrena el DQN y guarda la red para evaluarla en otra ejecución."""

import json
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

# Añadimos la carpeta raíz donde está el entorno compartido.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import algoritmo1.dqn.algoritmo as algoritmo
import comun.experimentos as exp
import comun.graficas as graf
import comun.terminal_entrenamiento as terminal


def main():
    """Entrena y guarda una red independiente por semilla."""
    torch.set_num_threads(1)

    # Localizamos el YAML y cargamos la configuración del entreno.
    carpeta, config = exp.cargar_experimento(__file__)
    entrenamiento = config["entrenamiento"]
    # Preparamos los escenarios de validación y las semillas de entrenamiento.
    validacion = exp.escenarios(config["validacion"])
    semillas = exp.semillas_entrenamiento(config)

    # Reunimos los parámetros del DQN y comprobamos que sean coherentes.
    params = {**config["dqn"], "pasos": entrenamiento["pasos"],
              "validar_cada": config["validacion"]["cada_pasos"]}
    if params["pasos"] < params["tam_lote"] or params["validar_cada"] < 1:
        raise ValueError("Revisa los pasos, el lote y la frecuencia de validación.")

    # Preparamos la carpeta de salida y el resumen de entrenamiento.
    directorio = carpeta / entrenamiento["salida"]
    exp.preparar_salida(directorio)
    c = params["frecuencia_red_objetivo"]
    resumen = {
        "parametros_comunes": params,
        "configuracion": config,
        "entrenamientos": [],
    }
    curvas = {}
    inicio = perf_counter() # para medir lo que dura el entrenamiento

    # Mostramos por pantalla los parámetros del entrenamiento.
    red_oculta = "×".join(map(str, params["hidden_layer_sizes"]))
    terminal.mostrar_inicio("DQN", semillas, params["pasos"],
                   f"gamma {params['gamma']:g} | red {red_oculta} | lote {params['tam_lote']} "
                   f"| red objetivo cada {c} actualizaciones")

    # Entrenamos una red independiente por semilla y guardamos la mejor y la final.
    for indice, semilla in enumerate(semillas, 1):
        progreso = terminal.Progreso(semilla, indice, len(semillas), params["pasos"])
        historial = curvas[f"Semilla {semilla}"] = []
        carpeta_semilla = directorio / f"semilla_{semilla}"
        carpeta_semilla.mkdir()
        mejor = None

        # Definimos funciones auxiliares para guardar la red y validar el modelo en los escenarios de validación.
        def guardar_red(red, nombre):
            """Escribe primero en un archivo temporal y coloca el modelo completo en la ruta definitiva."""
            modelo = {
                "num_entradas": red[0].in_features,
                "num_acciones": red[-1].out_features,
                "capas_intermedias": params["hidden_layer_sizes"],
                "estado_relativo": params["estado_relativo"],
                "pesos": red.state_dict(),
            }
            with TemporaryDirectory(dir=carpeta_semilla) as carpeta_temporal:
                temporal = Path(carpeta_temporal) / nombre
                torch.save(modelo, temporal)
                temporal.replace(carpeta_semilla / nombre)

        def validar(paso, red):
            """Valida la red en los escenarios de validación y guarda la mejor."""
            nonlocal mejor
            resultados = algoritmo.evaluar(
                partial(algoritmo.politica_dqn, red), validacion,
                estado_relativo=params["estado_relativo"], detalle=True,
                penalizacion_choque=config["test"]["penalizacion_choque"]
            )
            punto = graf.registrar_validacion(historial, paso, [(ep["retorno"], ep["exito"]) for ep in resultados])
            punto["choques"] = sum(ep["choque"] for ep in resultados)
            progreso.validar(punto, len(validacion))
            if paso > 0 and (mejor is None or exp.puntuacion_validacion(punto) > exp.puntuacion_validacion(mejor)):
                guardar_red(red, "modelo_mejor.pt")
                mejor = punto

        # Entrenamos la red y guardamos los resultados.
        red, actualizaciones, perdida = algoritmo.entrenar(
            {**params, "semilla": semilla}, al_validar=validar, al_progresar=progreso.actualizar,
        )
        # Si no se ha hehco ningn aactualización y, por tanto, la red no ha cambiado, se lanza un error. También si la última pérdida no es finita.
        if actualizaciones == 0 or not np.isfinite(perdida):
            raise RuntimeError("El entrenamiento no produjo una actualización DQN válida.")
        progreso.terminar()

        guardar_red(red, "modelo_final.pt")

        resumen["entrenamientos"].append({
            "semilla": semilla,
            "modelo": f"semilla_{semilla}/modelo_mejor.pt",
            "modelo_final": f"semilla_{semilla}/modelo_final.pt",
            "validacion_mejor": mejor,
            "actualizaciones": actualizaciones,
            "segundos": progreso.segundos(),
            "ultima_perdida": perdida,
        })

        print(f"Modelos guardados | {carpeta_semilla} | mejor en paso {mejor['paso']}")
        nombre_curva = f"Semilla {semilla}"
        graf.guardar_aprendizaje(directorio / f"aprendizaje_dqn_semilla{semilla}",
                           "DQN", {nombre_curva: historial}, validacion)

    # Guardamos el resumen de entrenamiento general y las curvas de aprendizaje conjunta.
    ruta_resumen = directorio / "entrenamiento.json"
    with TemporaryDirectory(dir=directorio) as carpeta_temporal:
        temporal = Path(carpeta_temporal) / ruta_resumen.name
        temporal.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
        temporal.replace(ruta_resumen)

    terminal.mostrar_fin("DQN", len(semillas), inicio)
    print(f"Resumen guardado | {ruta_resumen}")
    graf.guardar_aprendizaje(directorio / "aprendizaje_dqn", "DQN", curvas, validacion, conjunta=True)


if __name__ == "__main__":
    main()
