"""PPO con aceleración y dirección continuas en parking-v0.

Tema 7, parte 2 (t7_p12.pdf): GAE en las diapositivas 52-55,
actualización PPO en 68-73 y política gaussiana en 76-81.
"""

from datetime import timedelta
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from entorno import vector_estado
from graficas import PASOS_ENTRE_VALIDACIONES
from algoritmo2.ppo.curriculo import AparcamientoGradual, estado_relativo


BONUS_APARCAMIENTO = 100.0
PESO_PROGRESO = 20.0
COSTE_PASO = 0.02
COSTE_CHOQUE = 10.0
GAMMA_PPO = 0.95
ANCHO_PPO = 128


class ActorCritico(nn.Module):
    def __init__(self, ancho=ANCHO_PPO, *, actor_transferido=False, relativo=False):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(12, ancho), nn.Tanh(), nn.Linear(ancho, ancho), nn.Tanh(), nn.Linear(ancho, 2)
        )
        if actor_transferido:
            self.actor = nn.Sequential(
                nn.Linear(12, ancho), nn.ReLU(), nn.Linear(ancho, ancho), nn.ReLU(),
                nn.Linear(ancho, ancho), nn.ReLU(), nn.Linear(ancho, 2),
            )
        self.critico = nn.Sequential(
            nn.Linear(12, ancho), nn.Tanh(), nn.Linear(ancho, ancho), nn.Tanh(), nn.Linear(ancho, 1)
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.9 if relativo else -0.5))
        if relativo:
            self.register_buffer("observacion_relativa", torch.tensor(True))

    def codificar(self, observacion):
        codificador = estado_relativo if hasattr(self, "observacion_relativa") else vector_estado
        return torch.from_numpy(codificador(observacion))

    def forward(self, estado):
        distribucion = Normal(self.actor(estado), self.log_std.clamp(-5, 2).exp())
        return distribucion, self.critico(estado).squeeze(-1)


def log_probabilidad(distribucion, latente):
    # Jacobiano de tanh calculado de forma estable cerca de los límites.
    log_jacobiano = 2 * (np.log(2) - latente - F.softplus(-2 * latente))
    return (distribucion.log_prob(latente) - log_jacobiano).sum(dim=-1)


def crear_entorno(render_mode=None):
    return gym.make(
        "parking-v0",
        render_mode=render_mode,
        config={
            "action": {"type": "ContinuousAction", "longitudinal": True, "lateral": True},
            "real_time_rendering": render_mode == "human",
        },
    )


def entrenar(env, modelo, pasos, semilla, *, gamma=GAMMA_PPO,
             recompensa_progreso=False, al_validar=None, tasa_actor=3e-4,
             normalizar_ventajas=False, bonus=BONUS_APARCAMIENTO):
    optimizador_actor = torch.optim.Adam(
        [*modelo.actor.parameters(), modelo.log_std], lr=tasa_actor
    )
    optimizador_critico = torch.optim.Adam(modelo.critico.parameters(), lr=3e-4)
    pasos_lote, tam_minilote, pasadas = 2048, 64, 10
    epsilon = 0.2
    gae_lambda = 0.95
    episodios_completados = exitos = 0
    nombre_recompensa = "progreso" if recompensa_progreso else "original"
    if isinstance(env, AparcamientoGradual):
        nombre_recompensa = "currículo"
    print(
        f"PPO | semilla {semilla} | {pasos} pasos previstos | gamma {gamma:g} | "
        f"recompensa {nombre_recompensa} | bonus por aparcar +{bonus:g}",
        flush=True,
    )
    comienzo = perf_counter()
    obs, _ = env.reset(seed=semilla)
    if recompensa_progreso:
        aparcamiento = env.unwrapped
        puntuacion = aparcamiento.compute_reward(obs["achieved_goal"], obs["desired_goal"], {})
    if al_validar is not None:
        al_validar(0, modelo)
    for inicio in range(0, pasos, pasos_lote):
        estados, latentes, log_probs, valores, finales, deltas = [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(min(pasos_lote, pasos - inicio)):
                estado = modelo.codificar(obs)
                distribucion, valor = modelo(estado)
                latente = distribucion.sample()
                siguiente, recompensa, terminado, truncado, info = env.step(latente.tanh().numpy())
                fin = terminado or truncado
                choque = fin and env.unwrapped.vehicle.crashed
                if recompensa_progreso:
                    puntuacion_siguiente = aparcamiento.compute_reward(
                        siguiente["achieved_goal"], siguiente["desired_goal"], {}
                    )
                    # Premia mejorar la posición y la orientación entre dos pasos.
                    recompensa = PESO_PROGRESO * (puntuacion_siguiente - puntuacion) - COSTE_PASO
                    if choque:
                        recompensa -= COSTE_CHOQUE
                if fin:
                    episodios_completados += 1
                    if info["is_success"] and not choque:
                        exitos += 1
                        recompensa += bonus
                valor_siguiente = 0.0
                if not terminado:
                    valor_siguiente = modelo.critico(
                        modelo.codificar(siguiente)
                    ).item()
                deltas.append(recompensa + gamma * valor_siguiente - valor.item())
                estados.append(estado)
                latentes.append(latente)
                log_probs.append(log_probabilidad(distribucion, latente))
                valores.append(valor)
                finales.append(fin)
                obs = env.reset()[0] if fin else siguiente
                if recompensa_progreso:
                    puntuacion = (
                        aparcamiento.compute_reward(obs["achieved_goal"], obs["desired_goal"], {})
                        if fin else puntuacion_siguiente
                    )

        # GAE acumula residuos TD dentro de cada trayectoria.
        ventajas = torch.empty(len(estados))
        acumulada = 0.0
        for i in reversed(range(len(estados))):
            acumulada = deltas[i] + gamma * gae_lambda * acumulada * (not finales[i])
            ventajas[i] = acumulada
        objetivos = ventajas + torch.stack(valores)
        if normalizar_ventajas:
            ventajas = (ventajas - ventajas.mean()) / (ventajas.std(unbiased=False) + 1e-8)
        estados = torch.stack(estados)
        latentes = torch.stack(latentes)
        log_probs = torch.stack(log_probs)
        for _ in range(pasadas):
            for lote in torch.randperm(len(estados)).split(tam_minilote):
                distribucion, valor = modelo(estados[lote])
                # Las log-probabilidades del muestreo fijan la política anterior del lote.
                ratio = (log_probabilidad(distribucion, latentes[lote]) - log_probs[lote]).exp()
                ventaja = ventajas[lote]
                recortado = ratio.clamp(1 - epsilon, 1 + epsilon) * ventaja
                perdida_actor = -torch.minimum(ratio * ventaja, recortado).mean()
                perdida_critico = F.mse_loss(valor, objetivos[lote])
                if not (torch.isfinite(perdida_actor) and torch.isfinite(perdida_critico)):
                    raise RuntimeError("La pérdida de PPO dejó de ser finita.")
                optimizador_actor.zero_grad()
                perdida_actor.backward()
                nn.utils.clip_grad_norm_([*modelo.actor.parameters(), modelo.log_std], 0.5)
                optimizador_actor.step()

                optimizador_critico.zero_grad()
                perdida_critico.backward()
                nn.utils.clip_grad_norm_(modelo.critico.parameters(), 0.5)
                optimizador_critico.step()
        completados = min(inicio + pasos_lote, pasos)
        if al_validar is not None and (
            completados % PASOS_ENTRE_VALIDACIONES == 0 or completados == pasos
        ):
            al_validar(completados, modelo)
        transcurrido = perf_counter() - comienzo
        tiempo = timedelta(seconds=round(transcurrido))
        if completados < pasos:
            restante = timedelta(seconds=round(transcurrido * (pasos - completados) / completados))
            avance = f"{tiempo} transcurridos | quedan ~{restante}"
        else:
            avance = f"tiempo total {tiempo}"
        print(
            f"PPO | semilla {semilla} | {completados}/{pasos} pasos | {avance} | "
            f"éxitos {exitos}/{episodios_completados} episodios completados",
            flush=True,
        )


@torch.no_grad()
def evaluar(env, modelo, semillas):
    episodios = []
    for semilla in semillas:
        obs, _ = env.reset(seed=semilla)
        env.action_space.seed(semilla)
        retorno = 0.0
        while True:
            if modelo is None:
                accion = env.action_space.sample()
            else:
                accion = modelo.actor(modelo.codificar(obs)).tanh().numpy()
            obs, recompensa, terminado, truncado, info = env.step(accion)
            retorno += recompensa
            if terminado or truncado:
                choque = bool(env.unwrapped.vehicle.crashed)
                episodios.append({
                    "semilla": semilla,
                    "retorno": float(retorno),
                    "exito": bool(info["is_success"]) and not choque,
                    "choque": choque,
                })
                break
    return {
        "retorno_medio": float(np.mean([episodio["retorno"] for episodio in episodios])),
        "exitos": sum(episodio["exito"] for episodio in episodios),
        "choques": sum(episodio["choque"] for episodio in episodios),
        "episodios": episodios,
    }
