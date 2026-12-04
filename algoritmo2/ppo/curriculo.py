"""Entrenamiento gradual para aprender a aparcar con una política aleatoria inicial."""

from collections import deque

import gymnasium as gym
import numpy as np


def estado_relativo(obs):
    coche, plaza = obs["observation"], obs["desired_goal"]
    eje = plaza[4:6]
    lateral = np.array([-eje[1], eje[0]])
    distancia = (coche[:2] - plaza[:2]) * 5
    rumbo = coche[4:6]
    velocidad = coche[2:4]
    return np.array([
        distancia @ eje, distancia @ lateral, rumbo @ eje, rumbo @ lateral,
        velocidad @ rumbo, coche[0] * 4, coche[1] * 4, *rumbo, *eje, plaza[0] * 4,
    ], dtype=np.float32)


def potencial(obs):
    x, y, alineacion, *_ = estado_relativo(obs)
    distancia = np.hypot(x, y)
    return -float(distancia + 0.6 * (1 - alineacion) * np.exp(-distancia))


class AparcamientoGradual(gym.Wrapper):
    """Amplía la distancia y el giro iniciales según el éxito de los últimos episodios."""

    def __init__(self, env):
        super().__init__(env)
        self.nivel = 0
        self.resultados = deque(maxlen=40)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        aparcamiento = self.unwrapped
        coche = aparcamiento.vehicle
        rng = aparcamiento.np_random
        # Los inicios originales también aparecen mientras se amplía la dificultad.
        if self.nivel < 10 and rng.random() >= 0.02 * self.nivel:
            dificultad = self.nivel / 10
            meta = coche.goal
            eje = np.array([np.cos(meta.heading), np.sin(meta.heading)])
            lateral = np.array([-eje[1], eje[0]])
            cerca = meta.position - rng.uniform(4.0, 7.0) * eje
            cerca += rng.uniform(-1.0, 1.0) * lateral
            coche.position = (1 - dificultad) * cerca + dificultad * coche.position
            giro = 0.25 + dificultad * np.pi
            coche.heading = meta.heading + rng.uniform(-giro, giro)
            coche.on_state_update()
            obs = aparcamiento.observation_type.observe()
        self.potencial_anterior = potencial(obs)
        self.pasos = 0
        return obs, info

    def step(self, action):
        obs, _, terminado, truncado, info = self.env.step(action)
        self.pasos += 1
        choque = self.unwrapped.vehicle.crashed
        exito = bool(info["is_success"]) and not choque
        actual = potencial(obs)
        recompensa = 5 * (actual - self.potencial_anterior) + 0.08 * actual - 0.015
        recompensa -= 5 * choque
        self.potencial_anterior = actual
        truncado = truncado or (not terminado and self.pasos >= 100)
        if (terminado or truncado) and self.nivel < 10:
            self.resultados.append(exito)
            if len(self.resultados) == self.resultados.maxlen and sum(self.resultados) >= 30:
                self.nivel += 1
                self.resultados.clear()
                print(f"Currículo PPO | nivel {self.nivel}/10", flush=True)
        return obs, recompensa, terminado, truncado, info
