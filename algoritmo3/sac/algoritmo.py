"""Configuración del cuaderno parking_her.ipynb de HighwayEnv."""

import gymnasium as gym
import highway_env


PASOS_ENTRENAMIENTO = 50_000
EPISODIOS_TEST = 10
MINILOTE_CUADERNO = 1024


def crear_entorno(render_mode=None):
    return gym.make("parking-v0", render_mode=render_mode)


def crear_modelo(env, *, batch_size=MINILOTE_CUADERNO, semilla=None,
                capas=(512, 512, 512), tasa=1e-3, gamma=0.95, tau=0.05,
                entropia_inicial=1.0):
    from stable_baselines3 import SAC, HerReplayBuffer

    return SAC(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"},
        buffer_size=1_000_000,
        learning_rate=tasa,
        gamma=gamma,
        batch_size=batch_size,
        tau=tau,
        ent_coef=f"auto_{entropia_inicial:g}",
        policy_kwargs={"net_arch": list(capas)},
        seed=semilla,
        verbose=1,
    )


def evaluar_modelo(env, modelo, semillas):
    """Evalúa la acción determinista y conserva el motivo del fin del episodio."""
    episodios = []
    for semilla in semillas:
        obs, _ = env.reset(seed=semilla)
        retorno = 0.0
        pasos = 0
        while True:
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, recompensa, terminado, truncado, info = env.step(accion)
            retorno += float(recompensa)
            pasos += 1
            if terminado or truncado:
                break
        choque = bool(info["crashed"])
        episodios.append({"semilla": semilla, "pasos": pasos, "retorno": retorno,
                          "exito": bool(info["is_success"]) and not choque, "choque": choque})
    return episodios
