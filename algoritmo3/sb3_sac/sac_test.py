"""Evalúa SAC con HER en los diez episodios del protocolo de HighwayEnv."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import algoritmo3.sac.algoritmo as algoritmo
import algoritmo3.sb3_sac.modelo as modelo_sb3
import comun.graficas as graf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", type=Path,
                        default=Path(__file__).resolve().parent / "resultados" / "sac_her.zip")
    parser.add_argument("--mostrar", action="store_true", help="Muestra la simulación 2D.")
    parser.add_argument("--episodios", type=int, default=modelo_sb3.EPISODIOS_TEST)
    parser.add_argument("--semilla-inicial", type=int, default=1000)
    parser.add_argument("--informe", type=Path, help="Ruta del JSON para esta evaluación.")
    args = parser.parse_args()
    if not args.modelo.is_file():
        parser.error(f"Falta {args.modelo}. Entrena primero con sb3_sac/sac_train.py.")
    if args.episodios < 1 or args.semilla_inicial < 0:
        parser.error("Usa al menos un episodio y una semilla inicial no negativa.")

    torch.set_num_threads(1)
    semillas = range(args.semilla_inicial, args.semilla_inicial + args.episodios)
    with algoritmo.crear_entorno("human" if args.mostrar else None) as env:
        modelo = SAC.load(args.modelo, env=env)
        episodios = algoritmo.evaluar_modelo(env, modelo, semillas)
    for ep in episodios:
        resultado = "aparcó" if ep["exito"] else "choque" if ep["choque"] else "límite de tiempo"
        print(f"Escenario {ep['semilla']} | {resultado} | "
              f"{ep['pasos']} pasos | retorno {ep['retorno']:.2f}", flush=True)

    resumen = {
        "modelo": str(args.modelo),
        "exitos": sum(ep["exito"] for ep in episodios),
        "choques": sum(ep["choque"] for ep in episodios),
        "agotados": sum(not (ep["exito"] or ep["choque"]) for ep in episodios),
        "retorno_medio": float(np.mean([ep["retorno"] for ep in episodios])),
        "episodios": episodios,
    }
    ruta = args.informe or args.modelo.with_name("evaluacion_sac.json")
    ruta.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    graf.guardar_grafica_test(ruta.with_suffix(".png"), "SAC + HER", semillas,
                         {"SAC + HER": [ep["retorno"] for ep in episodios]})
    print(f"SAC + HER | éxitos {resumen['exitos']}/{args.episodios} | "
          f"choques {resumen['choques']} | retorno medio {resumen['retorno_medio']:.2f}")


if __name__ == "__main__":
    main()
