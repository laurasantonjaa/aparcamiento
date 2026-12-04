"""Inicializa el actor PPO con la política de un SAC local ya entrenado."""

import torch
from torch import nn

from algoritmo2.ppo.algoritmo import ActorCritico


@torch.no_grad()
def importar_actor(ruta, env):
    from stable_baselines3 import SAC

    sac = SAC.load(ruta, env=env, device="cpu")
    actor = sac.actor
    entradas = list(actor.features_extractor.extractors)
    if entradas != ["achieved_goal", "desired_goal", "observation"]:
        raise ValueError(f"Orden de observaciones SAC incompatible: {entradas}")

    capas = list(actor.latent_pi)
    if len(capas) != 6 or not all(isinstance(capa, nn.ReLU) for capa in capas[1::2]):
        raise ValueError("Se esperaba un actor SAC con tres capas ocultas ReLU.")
    primera = capas[0]
    ancho = primera.out_features
    if primera.in_features != 18 or any(capa.weight.shape != (ancho, ancho) for capa in capas[2::2]):
        raise ValueError("Se esperaba un actor SAC con tres capas ReLU del mismo ancho.")
    modelo = ActorCritico(ancho, actor_transferido=True)

    # En parking-v0, achieved_goal y observation contienen los mismos seis valores.
    peso_conseguido, peso_objetivo, peso_coche = primera.weight.split(6, dim=1)
    modelo.actor[0].weight.copy_(torch.cat((peso_conseguido + peso_coche, peso_objetivo), dim=1))
    modelo.actor[0].bias.copy_(primera.bias)
    modelo.actor[2].load_state_dict(actor.latent_pi[2].state_dict())
    modelo.actor[4].load_state_dict(actor.latent_pi[4].state_dict())
    modelo.actor[6].load_state_dict(actor.mu.state_dict())
    # Conserva la maniobra inicial durante la recogida de experiencias de PPO.
    modelo.log_std.fill_(-3.5)
    return modelo
