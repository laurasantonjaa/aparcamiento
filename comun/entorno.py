"""Configuración compartida del aparcamiento y preparación de observaciones."""

import gymnasium as gym
import highway_env  # Importarlo registra parking-v0 en Gymnasium.
import numpy as np


def crear_entorno(
    render_mode=None, offscreen_rendering=False, *, controles="discretos", duracion=None,
):
    """
    Abre el aparcamiento con los controles y la duración solicitados.

    render_mode: None para simular sin imagen, "human" para ver la ventana o "rgb_array" para obtener una imagen.
    offscreen_rendering: True para dibujar sin abrir una ventana. Por defecto es False
    controles: "discretos" o "continuos".
    duracion: límite por intento en segundos. None usa el límite del simulador.
    """

    # Creamos el diccionario de configuración del aparcamiento.
    config = {"offscreen_rendering": offscreen_rendering}

    # Elegimos cómo se puede mover el coche.
    if controles == "discretos":
        # Usar las 9 combinaciones fijas de aceleración y dirección.
        config["action"] = {"type": "DiscreteAction", "actions_per_axis": 3}
    elif controles == "continuos":
        # Usar 2 números: uno de aceleración y otro de dirección, ambos entre -1 y 1.
        config["action"] = {
            "type": "ContinuousAction", "longitudinal": True, "lateral": True,}
    else:
        raise ValueError(f"Controles desconocidos: {controles}")

    # Si se abre la ventana en modo "human", mostrar el coche en tiempo real.
    config["real_time_rendering"] = render_mode == "human"

    # Añadimos la duración máxima de cada episodio si se especifica.
    if duracion is not None:
        config["duration"] = duracion

    # Creamos el simulador con la configuración solicitada.
    env = gym.make("parking-v0", render_mode=render_mode, config=config)

    if controles == "discretos" and render_mode == "human":
        # Fijamos la vista de la cámara en el centro del aparcamiento.
        aparcamiento = env.unwrapped
        centro_fijo = aparcamiento.vehicle.position.copy()
        aparcamiento.viewer.window_position = lambda: centro_fijo

    return env


def vector_estado(obs):
    """Junta los seis números del coche y los seis de la plaza.

    Cada grupo contiene posición (x, y), velocidad (vx, vy)
    y orientación (cos_h, sin_h).
    """
    return np.concatenate((obs["observation"], obs["desired_goal"]), dtype=np.float32)
