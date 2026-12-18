"""Entrena SAC con HER según el cuaderno oficial de HighwayEnv."""

import argparse
import json
import math
import sys
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import algoritmo3.sac.algoritmo as algoritmo
import algoritmo3.sb3_sac.modelo as modelo_sb3


class Seguimiento(BaseCallback):
    """Registra episodios con la recompensa del entorno durante el entrenamiento."""

    def __init__(self, pasos, salida, validar_cada):
        super().__init__()
        self.pasos = pasos
        self.episodios = []
        self.validaciones = []
        self.salida = salida
        self.validar_cada = validar_cada
        self.mejor = None

    def _on_training_start(self):
        self.inicio = perf_counter()
        print(f"SAC + HER | {self.model.device} | {self.pasos} pasos | "
              f"minilote {self.model.batch_size} | semilla {self.model.seed}", flush=True)

    def _on_step(self):
        info, = self.locals["infos"]
        if "episode" in info:
            episodio = info["episode"]
            self.episodios.append({
                "paso": self.num_timesteps,
                "retorno": episodio["r"],
                "duracion": episodio["l"],
                "exito": bool(info["is_success"]) and not bool(info["crashed"]),
            })
        if self.num_timesteps % 1000 == 0:
            tiempo = timedelta(seconds=round(perf_counter() - self.inicio))
            exitos = sum(episodio["exito"] for episodio in self.episodios)
            print(f"SAC + HER | {self.num_timesteps}/{self.pasos} pasos | "
                  f"{tiempo} transcurridos | éxitos {exitos}/{len(self.episodios)}", flush=True)
        return True

    def _on_rollout_start(self):
        if self.validar_cada and self.num_timesteps and self.num_timesteps % self.validar_cada == 0:
            self.validar()

    def _on_training_end(self):
        if self.validar_cada:
            self.validar()

    def validar(self):
        with algoritmo.crear_entorno() as env:
            episodios = algoritmo.evaluar_modelo(env, self.model, range(3000, 3010))
        exitos = sum(ep["exito"] for ep in episodios)
        choques = sum(ep["choque"] for ep in episodios)
        retorno = float(np.mean([ep["retorno"] for ep in episodios]))
        puntuacion = (exitos, -choques)
        if self.mejor is None or puntuacion > self.mejor:
            self.mejor = puntuacion
            self.model.save(self.salida / "sac_her_mejor.zip")
        self.validaciones.append({"paso": self.num_timesteps, "exitos": exitos,
                                  "choques": choques, "retorno_medio": retorno,
                                  "episodios": episodios})
        print(f"Validación SAC | paso {self.num_timesteps} | "
              f"éxitos {exitos}/{len(episodios)} | choques {choques}", flush=True)


def guardar_curva(episodios, salida):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 6), layout="constrained")
    retorno, exitos = fig.subplots(2, 1, sharex=True)
    if episodios:
        pasos = [episodio["paso"] for episodio in episodios]
        recompensas = [episodio["retorno"] for episodio in episodios]
        aparcamientos = [episodio["exito"] for episodio in episodios]
        ventana = min(20, len(episodios))
        pesos = np.ones(ventana) / ventana
        retorno.plot(pasos, recompensas, alpha=0.3, label="Por episodio")
        retorno.plot(pasos[ventana - 1:], np.convolve(recompensas, pesos, mode="valid"),
                     label=f"Media de {ventana} episodios")
        exitos.plot(pasos[ventana - 1:], 100 * np.convolve(aparcamientos, pesos, mode="valid"))
        retorno.legend()
    fig.suptitle("SAC + HER · Episodios de entrenamiento")
    retorno.set_ylabel("Retorno")
    exitos.set(xlabel="Pasos de entrenamiento", ylabel="Aparcamientos (%)", ylim=(-3, 103))
    for eje in (retorno, exitos):
        eje.grid(alpha=0.25)
    fig.savefig(salida / "aprendizaje_sac.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasos", type=int, default=15_000,
                        help=f"Pasos de entrenamiento. El cuaderno usa {modelo_sb3.PASOS_ENTRENAMIENTO}.")
    parser.add_argument("--batch-size", type=int, default=modelo_sb3.MINILOTE_CUADERNO,
                        help="Número de transiciones por actualización.")
    parser.add_argument("--semilla", type=int, help="Semilla de entrenamiento.")
    parser.add_argument("--capas", nargs="+", type=int, default=[512, 512, 512])
    parser.add_argument("--tasa", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--entropia-inicial", type=float, default=1.0)
    parser.add_argument("--validar-cada", type=int, default=0,
                        help="Valida periódicamente en 10 escenarios aparte. Cero lo desactiva.")
    parser.add_argument("--salida", type=Path, default=Path(__file__).resolve().parent / "resultados")
    args = parser.parse_args()
    if args.pasos < 1:
        parser.error("Usa al menos un paso.")
    if args.batch_size < 1:
        parser.error("El minilote debe tener al menos una transición.")
    if args.semilla is not None and not 0 <= args.semilla < 2**32:
        parser.error("La semilla debe estar entre 0 y 4294967295.")
    if any(unidades < 1 for unidades in args.capas) or args.validar_cada < 0:
        parser.error("Usa capas de tamaño positivo y un intervalo de validación no negativo.")
    if not (math.isfinite(args.tasa) and args.tasa > 0
            and math.isfinite(args.entropia_inicial) and args.entropia_inicial > 0
            and 0 <= args.gamma <= 1 and 0 < args.tau <= 1):
        parser.error("Usa tasa y entropía inicial positivas, gamma en [0, 1] y tau en (0, 1].")
    args.salida.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(min(2, torch.get_num_threads()))
    ruta = args.salida / "sac_her.zip"
    for intento in range(1, 6):
        seguimiento = Seguimiento(args.pasos, args.salida, args.validar_cada)
        try:
            with algoritmo.crear_entorno() as env:
                modelo = modelo_sb3.crear_modelo(
                    env, batch_size=args.batch_size, semilla=args.semilla, capas=args.capas,
                    tasa=args.tasa, gamma=args.gamma, tau=args.tau, entropia_inicial=args.entropia_inicial,
                )
                modelo.learn(args.pasos, callback=seguimiento)
                modelo.save(ruta)
            break
        except RuntimeError as error:
            # El valor por defecto de learning_starts puede adelantarse al primer fin.
            error_arranque = str(error).startswith("Unable to sample before the end of the first episode")
            if intento == 5 or args.semilla is not None or not error_arranque:
                raise
            print(f"HER aún no tenía episodios completos. Reiniciando el intento {intento}/5.",
                  flush=True)
    segundos = perf_counter() - seguimiento.inicio
    informe = {
        "pasos": modelo.num_timesteps,
        "segundos": segundos,
        "dispositivo": str(modelo.device),
        "batch_size": modelo.batch_size,
        "semilla": modelo.seed,
        "capas": args.capas,
        "tasa": args.tasa,
        "gamma": args.gamma,
        "tau": args.tau,
        "entropia_inicial": args.entropia_inicial,
        "validaciones": seguimiento.validaciones,
        "episodios": seguimiento.episodios,
    }
    (args.salida / "entrenamiento_sac.json").write_text(
        json.dumps(informe, indent=2) + "\n", encoding="utf-8"
    )
    guardar_curva(seguimiento.episodios, args.salida)
    print(f"Modelo guardado en {ruta} | tiempo total {timedelta(seconds=round(segundos))}")


if __name__ == "__main__":
    main()
