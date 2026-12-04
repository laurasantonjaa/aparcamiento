"""Evalúa cada modelo DQN, promedia sus resultados y los compara con el agente aleatorio."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

# Al ejecutar con ▶, añadimos la raíz donde está el entorno compartido.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algoritmo1.dqn.algoritmo import (
    FRECUENCIA_RED_OBJETIVO,
    PENALIZACION_CHOQUE,
    RUTA_RESULTADOS,
    SEMILLAS_ENTRENAMIENTO,
    crear_red,
    evaluar,
    mostrar_episodio,
    politica_aleatoria,
    politica_dqn,
)
from graficas import guardar_grafica_test

SEMILLAS_EVALUACION = tuple(range(100, 120))


def medir(nombre, politica, *, diagnostico=False, estado_relativo=False):
    """Evalúa una política y muestra el resultado de sus 20 escenarios."""
    print(f"Diagnóstico de {nombre}", flush=True)
    resultados = evaluar(
        politica, SEMILLAS_EVALUACION, diagnostico=diagnostico, estado_relativo=estado_relativo,
    )
    retornos, exitos = zip(*resultados)
    retorno_medio = float(np.mean(retornos))
    aparcados = sum(exitos)
    print(f"{nombre} | retorno medio = {retorno_medio:.2f} | éxitos = {aparcados}/{len(exitos)}")
    return {
        "retorno_medio": retorno_medio,
        "tasa_exito": aparcados / len(exitos),
        "retornos": [float(retorno) for retorno in retornos],
    }


def main():
    """Evalúa los modelos guardados o uno indicado con --modelo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", type=Path, help="Ruta al .pt para evaluar solo ese modelo.")
    parser.add_argument(
        "--ver", action=argparse.BooleanOptionalAction, default=True,
        help="Abre la ventana 2D tras la evaluación. Usa --no-ver para omitirla.",
    )
    args = parser.parse_args()
    directorio = RUTA_RESULTADOS / f"c{FRECUENCIA_RED_OBJETIVO}"
    rutas_modelos = ((None, args.modelo),) if args.modelo is not None else tuple(
        (semilla, directorio / f"dqn_semilla{semilla}.pt") for semilla in SEMILLAS_ENTRENAMIENTO
    )
    torch.set_num_threads(1)
    redes = []
    for semilla, ruta in rutas_modelos:
        try:
            modelo = torch.load(ruta, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            parser.error(f"Falta el modelo {ruta}. Entrena primero o indica su ruta con --modelo.")
        red = crear_red(modelo["num_entradas"], modelo["num_acciones"], modelo["capas_intermedias"])
        red.load_state_dict(modelo["pesos"])
        redes.append((semilla, ruta, red.eval(), modelo.get("estado_relativo", False)))

    resumen = {
        "semillas_evaluacion": SEMILLAS_EVALUACION,
        "penalizacion_choque": PENALIZACION_CHOQUE,
        "aleatorio": medir("Aleatorio", politica_aleatoria),
        "modelos": [],
    }
    for semilla, ruta, red, estado_relativo in redes:
        nombre = f"DQN (semilla de entrenamiento {semilla})" if semilla is not None else "DQN"
        metricas = medir(
            nombre, partial(politica_dqn, red), diagnostico=True, estado_relativo=estado_relativo,
        )
        resumen["modelos"].append({"semilla": semilla, "modelo": ruta.name, **metricas})

    if args.modelo is None:
        for metrica in ("retorno_medio", "tasa_exito"):
            valores = [modelo[metrica] for modelo in resumen["modelos"]]
            resumen[metrica] = {
                "media": float(np.mean(valores)),
                "desviacion_tipica": float(np.std(valores, ddof=1)) if len(valores) > 1 else None,
            }
        print(f"Promedio DQN ({len(redes)} modelos) | retorno medio = {resumen['retorno_medio']['media']:.2f} | "
              f"tasa de éxito media = {resumen['tasa_exito']['media']:.1%}")

        ruta_resumen = directorio / "evaluacion.json"
        with TemporaryDirectory(dir=directorio) as carpeta_temporal:
            temporal = Path(carpeta_temporal) / ruta_resumen.name
            temporal.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
            temporal.replace(ruta_resumen)
        print(f"Evaluación guardada en {ruta_resumen}")

    ruta_grafica = (
        directorio / "evaluacion.png" if args.modelo is None else
        args.modelo.with_name(f"evaluacion_{args.modelo.stem}.png")
    )
    series = {"Aleatorio": resumen["aleatorio"]["retornos"]}
    series.update({Path(modelo["modelo"]).stem: modelo["retornos"] for modelo in resumen["modelos"]})
    guardar_grafica_test(ruta_grafica, "DQN", SEMILLAS_EVALUACION, series)

    # Si la visualización está activada, mostramos un episodio del DQN.
    if args.ver:
        _, ruta, red, estado_relativo = redes[0]
        print(f"Abriendo un episodio visual de {ruta.name}. Puedes cerrar la ventana.", flush=True)
        mostrar_episodio(red, SEMILLAS_EVALUACION[0], estado_relativo=estado_relativo)


if __name__ == "__main__":
    main()
