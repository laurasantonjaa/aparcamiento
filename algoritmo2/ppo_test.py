"""Evalúa un modelo PPO guardado y lo compara con un agente aleatorio continuo."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algoritmo2.ppo.algoritmo import ANCHO_PPO, ActorCritico, crear_entorno, evaluar
from graficas import guardar_grafica_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", type=Path, help="Por defecto, el mejor modelo de la semilla 7.")
    parser.add_argument("--episodios", type=int, default=20)
    parser.add_argument("--semilla-inicial", type=int, default=1000)
    parser.add_argument("--informe", type=Path, help="Ruta del informe JSON.")
    parser.add_argument("--mostrar", action="store_true", help="Visualiza la evaluación del PPO.")
    args = parser.parse_args()
    if args.modelo is None:
        resultados = Path(__file__).parent / "resultados"
        args.modelo = resultados / f"red{ANCHO_PPO}" / "ppo_semilla7_mejor.pt"
        anterior = resultados / "ppo_semilla7.pt"
        if not args.modelo.is_file() and anterior.is_file():
            args.modelo = anterior
    if args.episodios < 1:
        parser.error("Usa al menos un episodio.")
    if args.semilla_inicial < 0:
        parser.error("La semilla inicial debe ser no negativa.")
    if not args.modelo.is_file():
        parser.error(f"No existe el modelo {args.modelo}. Entrénalo con ppo_train.py.")

    print(f"Test PPO | modelo {args.modelo.stem} | {args.episodios} escenarios", flush=True)
    comienzo = perf_counter()
    torch.set_num_threads(1)
    pesos = torch.load(args.modelo, map_location="cpu", weights_only=True)
    modelo = ActorCritico(
        ancho=pesos["actor.0.weight"].shape[0],
        actor_transferido="actor.6.weight" in pesos,
        relativo="observacion_relativa" in pesos,
    )
    modelo.load_state_dict(pesos)
    modelo.eval()

    semillas = range(args.semilla_inicial, args.semilla_inicial + args.episodios)
    env = crear_entorno()
    try:
        aleatorio = evaluar(env, None, semillas)
    finally:
        env.close()

    env = crear_entorno("human" if args.mostrar else None)
    try:
        ppo = evaluar(env, modelo, semillas)
    finally:
        env.close()

    resumen = {"modelo": str(args.modelo), "aleatorio": aleatorio, "ppo": ppo}
    sufijo = "" if args.semilla_inicial == 1000 else f"_desde{args.semilla_inicial}"
    informe = args.informe or args.modelo.with_name(f"evaluacion_{args.modelo.stem}{sufijo}.json")
    informe.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print(f"Resultados guardados en {informe}")

    for nombre, metricas in (("Aleatorio", aleatorio), ("PPO", ppo)):
        print(f"{nombre} | éxitos {metricas['exitos']}/{args.episodios} | "
              f"choques {metricas['choques']} | retorno medio {metricas['retorno_medio']:.2f}")
    guardar_grafica_test(
        informe.with_suffix(".png"), "PPO", semillas,
        {nombre: [ep["retorno"] for ep in metricas["episodios"]]
         for nombre, metricas in (("Aleatorio", aleatorio), (args.modelo.stem, ppo))},
    )
    print(f"Tiempo total del test: {perf_counter() - comienzo:.1f} s")


if __name__ == "__main__":
    main()
