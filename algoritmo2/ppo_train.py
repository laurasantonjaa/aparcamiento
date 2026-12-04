"""Entrena PPO con acciones continuas y guarda el modelo."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algoritmo2.ppo.algoritmo import (
    ANCHO_PPO, BONUS_APARCAMIENTO, GAMMA_PPO, ActorCritico, crear_entorno, entrenar, evaluar,
)
from algoritmo2.ppo.curriculo import AparcamientoGradual
from graficas import SEMILLAS_VALIDACION, guardar_aprendizaje, registrar_validacion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasos", type=int, default=60_000)
    parser.add_argument("--semilla", type=int, default=7)
    parser.add_argument("--gamma", type=float, help="Factor de descuento.")
    parser.add_argument("--ancho", type=int, help="Unidades por capa oculta (128 por defecto).")
    parser.add_argument("--iniciar-desde-sac", type=Path, help="Modelo SAC del que importar el actor.")
    parser.add_argument("--curriculo", action="store_true", help="Entrena desde cero con inicios graduales.")
    parser.add_argument("--salida", type=Path, help="Por defecto, resultados/red<ancho>.")
    parser.add_argument(
        "--recompensa-progreso", action="store_true",
        help="Premia acercarse y alinearse con la plaza, y penaliza los choques.",
    )
    args = parser.parse_args()
    if args.gamma is None:
        args.gamma = 0.99 if args.curriculo else GAMMA_PPO
    if args.pasos < 2:
        parser.error("Usa al menos dos pasos.")
    if not 0 <= args.semilla < 2**32:
        parser.error("La semilla debe estar entre 0 y 4294967295.")
    if not 0 <= args.gamma <= 1:
        parser.error("Gamma debe estar entre 0 y 1.")
    if args.ancho is not None and args.ancho < 1:
        parser.error("El ancho de la red debe ser positivo.")
    if args.iniciar_desde_sac is not None and args.ancho is not None:
        parser.error("El ancho del actor transferido viene dado por el modelo SAC.")
    if args.iniciar_desde_sac is not None and not args.iniciar_desde_sac.is_file():
        parser.error(f"No existe el modelo SAC: {args.iniciar_desde_sac}")
    if args.curriculo and (args.iniciar_desde_sac is not None or args.recompensa_progreso):
        parser.error("El currículo usa pesos nuevos y su propia recompensa de entrenamiento.")

    torch.set_num_threads(1)
    torch.manual_seed(args.semilla)
    if args.iniciar_desde_sac is None:
        modelo = ActorCritico(args.ancho or ANCHO_PPO, relativo=args.curriculo)
        nombre_salida = f"red{args.ancho or ANCHO_PPO}"
        if args.curriculo:
            nombre_salida = f"curriculo_{nombre_salida}"
        tasa_actor = 3e-4
    else:
        from algoritmo2.ppo.transferencia import importar_actor

        with crear_entorno() as env:
            modelo = importar_actor(args.iniciar_desde_sac, env)
        nombre_salida = "transferencia_sac"
        tasa_actor = 1e-5
    historial = []
    salida = args.salida or Path(__file__).parent / "resultados" / nombre_salida
    salida.mkdir(parents=True, exist_ok=True)
    if args.iniciar_desde_sac is not None:
        torch.save(modelo.state_dict(), salida / f"ppo_semilla{args.semilla}_inicial.pt")
    ruta_mejor = salida / f"ppo_semilla{args.semilla}_mejor.pt"
    mejor = None

    def validar(paso, modelo):
        nonlocal mejor
        with crear_entorno() as env:
            resultados = evaluar(env, modelo, SEMILLAS_VALIDACION)
        episodios = resultados["episodios"]
        registrar_validacion(historial, paso, [(ep["retorno"], ep["exito"]) for ep in episodios])
        historial[-1]["choques"] = resultados["choques"]
        puntuacion = (resultados["exitos"], -resultados["choques"], paso)
        if paso > 0 and (mejor is None or puntuacion > mejor):
            with TemporaryDirectory(dir=salida) as carpeta:
                temporal = Path(carpeta) / ruta_mejor.name
                torch.save(modelo.state_dict(), temporal)
                temporal.replace(ruta_mejor)
            mejor = puntuacion
            print(f"Mejor PPO guardado | paso {paso} | "
                  f"éxitos {resultados['exitos']}/{len(episodios)} | "
                  f"choques {resultados['choques']}", flush=True)

    with crear_entorno() as env:
        entrenar(
            AparcamientoGradual(env) if args.curriculo else env,
            modelo, args.pasos, args.semilla, gamma=args.gamma,
            recompensa_progreso=args.recompensa_progreso, al_validar=validar,
            tasa_actor=tasa_actor,
            normalizar_ventajas=args.curriculo,
            bonus=10.0 if args.curriculo else BONUS_APARCAMIENTO,
        )

    ruta = salida / f"ppo_semilla{args.semilla}.pt"
    torch.save(modelo.state_dict(), ruta)
    print(f"Modelo guardado en {ruta}")
    for punto in historial:
        punto["seleccionado"] = punto["paso"] == mejor[2]
    print(f"Modelo seleccionado en el paso {mejor[2]}: {ruta_mejor}")
    ancho = modelo.actor[0].out_features
    profundidad = sum(isinstance(capa, torch.nn.Linear) for capa in modelo.actor) - 1
    guardar_aprendizaje(
        salida / f"aprendizaje_ppo_semilla{args.semilla}", "PPO",
        {f"Semilla {args.semilla} · red {'×'.join([str(ancho)] * profundidad)} · γ = {args.gamma:g}": historial},
    )


if __name__ == "__main__":
    main()
