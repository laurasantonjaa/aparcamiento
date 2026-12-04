"""Entrena el DQN y guarda la red para evaluarla en otra ejecución."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

# Al ejecutar con ▶, añadimos la raíz donde está el entorno compartido.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algoritmo1.dqn.algoritmo import (
    ESTADO_RELATIVO,
    FRECUENCIA_RED_OBJETIVO,
    PENALIZACION_CHOQUE,
    RUTA_RESULTADOS,
    SEMILLAS_ENTRENAMIENTO,
    entrenar,
    evaluar,
    politica_dqn,
)
from graficas import SEMILLAS_VALIDACION, guardar_aprendizaje, registrar_validacion


def main():
    """Entrena y guarda una red independiente por semilla."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasos", type=int, default=60_000, help="Pasos por entrenamiento.")
    parser.add_argument("--salida", type=Path, default=RUTA_RESULTADOS)
    args = parser.parse_args()
    if args.pasos < 32:
        parser.error("Usa al menos 32 pasos.")
    torch.set_num_threads(1)

    params = {
        "pasos": args.pasos,
        "hidden_layer_sizes": (64, 64),
        "learning_rate_init": 0.0005,
        "gamma": 0.99,
        "epsilon_inicial": 1.0,
        "epsilon_final": 0.1,
        "tam_memoria": 6_000,
        "tam_lote": 32,
        "frecuencia_red_objetivo": FRECUENCIA_RED_OBJETIVO,
        "penalizacion_choque": PENALIZACION_CHOQUE,
        "estado_relativo": ESTADO_RELATIVO,
    }

    c = params["frecuencia_red_objetivo"]
    directorio = args.salida / f"c{c}"
    directorio.mkdir(parents=True, exist_ok=True)
    resumen = {
        "parametros_comunes": params,
        "entrenamientos": [],
    }
    curvas = {}
    for semilla in SEMILLAS_ENTRENAMIENTO:
        historial = curvas[f"Semilla {semilla}"] = []

        def validar(paso, red):
            resultados = evaluar(
                partial(politica_dqn, red), SEMILLAS_VALIDACION,
                estado_relativo=params["estado_relativo"],
            )
            registrar_validacion(historial, paso, resultados)

        print(f"C={c} | semilla={semilla}", flush=True)
        inicio = perf_counter()
        red, actualizaciones, perdida = entrenar({**params, "semilla": semilla}, al_validar=validar)
        if actualizaciones == 0 or not np.isfinite(perdida):
            raise RuntimeError("El entrenamiento no produjo una actualización DQN válida.")
        minutos, segundos = divmod(round(perf_counter() - inicio), 60)
        print(f"{params['pasos']} pasos en {minutos} min {segundos:02d} s y {actualizaciones} actualizaciones.")
        print(f"Última pérdida cuadrática = {perdida:.4f}")

        nombre_modelo = f"dqn_semilla{semilla}.pt"
        modelo = {
            "num_entradas": red[0].in_features,
            "num_acciones": red[-1].out_features,
            "capas_intermedias": params["hidden_layer_sizes"],
            "estado_relativo": params["estado_relativo"],
            "pesos": red.state_dict(),
        }
        with TemporaryDirectory(dir=directorio) as carpeta_temporal:
            temporal = Path(carpeta_temporal) / nombre_modelo
            torch.save(modelo, temporal)
            temporal.replace(directorio / nombre_modelo)

        resumen["entrenamientos"].append({
            "semilla": semilla,
            "modelo": nombre_modelo,
            "actualizaciones": actualizaciones,
            "ultima_perdida": perdida,
        })

    ruta_resumen = directorio / "resumen.json"
    with TemporaryDirectory(dir=directorio) as carpeta_temporal:
        temporal = Path(carpeta_temporal) / ruta_resumen.name
        temporal.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
        temporal.replace(ruta_resumen)

    print(f"Resumen guardado en {ruta_resumen}")
    guardar_aprendizaje(directorio / "aprendizaje_dqn", "DQN", curvas)


if __name__ == "__main__":
    main()
