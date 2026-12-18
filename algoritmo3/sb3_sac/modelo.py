"""Configuración de SAC con HER en Stable-Baselines3."""

PASOS_ENTRENAMIENTO = 50_000
EPISODIOS_TEST = 10
MINILOTE_CUADERNO = 1024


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
