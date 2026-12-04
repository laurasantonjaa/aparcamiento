"""Configuración compartida del aparcamiento y observación para DQN."""

import gymnasium as gym
import highway_env  # Importarlo registra parking-v0 en Gymnasium.
import numpy as np

def crear_entorno(render_mode=None, offscreen_rendering=False):
    """Abre el aparcamiento de HighwayEnv con nueve acciones discretas."""
    env = gym.make(
        "parking-v0",
        render_mode=render_mode,
        config={
            "action": {"type": "DiscreteAction", "actions_per_axis": 3},
            "offscreen_rendering": offscreen_rendering,
            "real_time_rendering": render_mode == "human",
        },
    )
    if render_mode == "human":
        # Fijamos la vista de la cámara en el centro del aparcamiento.
        aparcamiento = env.unwrapped
        centro_fijo = aparcamiento.vehicle.position.copy()
        aparcamiento.viewer.window_position = lambda: centro_fijo

    return env

def vector_estado(obs):
    """Prepara los datos para el DQN uniendo los seis números del coche y los de la plaza.

    Cada grupo contiene posición (x, y), velocidad (vx, vy)
    y orientación (cos_h, sin_h).
    """
    return np.concatenate((obs["observation"], obs["desired_goal"]), dtype=np.float32)
