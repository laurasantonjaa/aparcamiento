"""SAC con ajuste de entropía y memoria HER para parking-v0."""

import math
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


CLAVES_ESTADO = ("achieved_goal", "desired_goal", "observation")


def codificar(obs):
    return np.concatenate([obs[clave] for clave in CLAVES_ESTADO], dtype=np.float32)


def capas_ocultas(entradas, capas):
    modulos = []
    for ancho in capas:
        modulos.extend((nn.Linear(entradas, ancho), nn.ReLU()))
        entradas = ancho
    return nn.Sequential(*modulos)


class Actor(nn.Module):
    """Construye una gaussiana y comprime las acciones al intervalo [-1, 1]."""

    def __init__(self, entradas, acciones, capas):
        super().__init__()
        self.tronco = capas_ocultas(entradas, capas)
        self.media = nn.Linear(capas[-1], acciones)
        self.log_std = nn.Linear(capas[-1], acciones)

    def distribucion(self, estado):
        rasgos = self.tronco(estado)
        return Normal(self.media(rasgos), self.log_std(rasgos).clamp(-20, 2).exp())

    def muestrear(self, estado):
        distribucion = self.distribucion(estado)
        latente = distribucion.rsample()
        # Corrección del cambio de variable al transformar la gaussiana con tanh.
        log_jacobiano = 2 * (math.log(2) - latente - F.softplus(-2 * latente))
        log_prob = (distribucion.log_prob(latente) - log_jacobiano).sum(dim=-1, keepdim=True)
        return latente.tanh(), log_prob

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        estado = torch.from_numpy(codificar(obs))
        distribucion = self.distribucion(estado)
        latente = distribucion.mean if deterministic else distribucion.sample()
        return latente.tanh().numpy(), None


class Criticos(nn.Module):
    def __init__(self, entradas, acciones, capas):
        super().__init__()
        self.q1 = nn.Sequential(capas_ocultas(entradas + acciones, capas), nn.Linear(capas[-1], 1))
        self.q2 = nn.Sequential(capas_ocultas(entradas + acciones, capas), nn.Linear(capas[-1], 1))

    def forward(self, estado, accion):
        entrada = torch.cat((estado, accion), dim=-1)
        return self.q1(entrada), self.q2(entrada)


class SAC:
    def __init__(self, entradas, acciones, capas, *, tasa, gamma, tau, alfa_inicial):
        self.actor = Actor(entradas, acciones, capas)
        self.criticos = Criticos(entradas, acciones, capas)
        self.objetivo = deepcopy(self.criticos).requires_grad_(False)
        self.log_alfa = nn.Parameter(torch.tensor(math.log(alfa_inicial), dtype=torch.float32))
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=tasa)
        self.opt_criticos = torch.optim.Adam(self.criticos.parameters(), lr=tasa)
        self.opt_alfa = torch.optim.Adam([self.log_alfa], lr=tasa)
        self.entropia_objetivo = -acciones
        self.gamma = gamma
        self.tau = tau

    def actualizar(self, lote):
        estado, accion, recompensa, siguiente, terminado = lote
        alfa = self.log_alfa.detach().exp()

        with torch.no_grad():
            accion_sig, log_prob_sig = self.actor.muestrear(siguiente)
            q_sig = torch.minimum(*self.objetivo(siguiente, accion_sig))
            objetivo = recompensa + self.gamma * (1 - terminado) * (q_sig - alfa * log_prob_sig)

        q1, q2 = self.criticos(estado, accion)
        perdida_q = F.mse_loss(q1, objetivo) + F.mse_loss(q2, objetivo)
        self.opt_criticos.zero_grad(set_to_none=True)
        perdida_q.backward()
        self.opt_criticos.step()

        # Durante la actualización del actor, el gradiente de Q pasa por la acción.
        self.criticos.requires_grad_(False)
        accion_actor, log_prob = self.actor.muestrear(estado)
        q_actor = torch.minimum(*self.criticos(estado, accion_actor))
        perdida_actor = (alfa * log_prob - q_actor).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        perdida_actor.backward()
        self.opt_actor.step()
        self.criticos.requires_grad_(True)

        perdida_alfa = -(self.log_alfa * (log_prob.detach() + self.entropia_objetivo)).mean()
        self.opt_alfa.zero_grad(set_to_none=True)
        perdida_alfa.backward()
        self.opt_alfa.step()

        with torch.no_grad():
            for destino, origen in zip(self.objetivo.parameters(), self.criticos.parameters()):
                destino.lerp_(origen, self.tau)
        return perdida_q.detach(), perdida_actor.detach(), self.log_alfa.detach().exp()


class Memoria:
    """Guarda el presupuesto completo y muestrea metas futuras dentro del episodio."""

    def __init__(self, capacidad, entradas, acciones, entorno, rng):
        self.estados = np.empty((capacidad, entradas), dtype=np.float32)
        self.siguientes = np.empty_like(self.estados)
        self.acciones = np.empty((capacidad, acciones), dtype=np.float32)
        self.recompensas = np.empty(capacidad, dtype=np.float32)
        self.terminales = np.empty(capacidad, dtype=np.bool_)
        self.choques = np.empty(capacidad, dtype=np.bool_)
        self.fin_episodio = np.empty(capacidad, dtype=np.intp)
        ancho_meta = entorno.observation_space["achieved_goal"].shape[0]
        self.lograda = slice(0, ancho_meta)
        self.deseada = slice(ancho_meta, 2 * ancho_meta)
        self.entorno = entorno.unwrapped
        self.rng = rng
        self.total = 0
        self.completas = 0

    def guardar(self, estado, accion, recompensa, siguiente, terminado, truncado, choque):
        indice = self.total
        self.estados[indice] = estado
        self.siguientes[indice] = siguiente
        self.acciones[indice] = accion
        self.recompensas[indice] = recompensa
        self.terminales[indice] = terminado
        self.choques[indice] = choque
        self.total += 1
        if terminado or truncado:
            self.fin_episodio[self.completas:self.total] = self.total
            self.completas = self.total

    def muestrear(self, tamano, usar_her):
        # Cuatro transiciones con meta alternativa por cada transición con la meta original.
        virtuales = 4 * tamano // 5 if usar_her and self.completas else 0
        indices = np.concatenate((
            self.rng.integers(self.completas, size=virtuales) if virtuales else np.empty(0, dtype=np.intp),
            self.rng.integers(self.total, size=tamano - virtuales),
        ))
        estados = self.estados[indices]
        siguientes = self.siguientes[indices]
        recompensas = self.recompensas[indices]
        terminales = self.terminales[indices]
        if virtuales:
            relabel = indices[:virtuales]
            futuros = self.rng.integers(relabel, self.fin_episodio[relabel])
            # La observación siguiente del índice actual ya es posterior a la acción.
            metas = self.siguientes[futuros, self.lograda]
            estados[:virtuales, self.deseada] = metas
            siguientes[:virtuales, self.deseada] = metas
            logrado = siguientes[:virtuales, self.lograda]
            cercania = self.entorno.compute_reward(logrado, metas, {})
            choques = self.choques[relabel]
            config = self.entorno.config
            recompensas[:virtuales] = cercania + config["collision_reward"] * choques
            terminales[:virtuales] = choques | (cercania > -config["success_goal_reward"])

        arrays = (estados, self.acciones[indices], recompensas[:, None],
                  siguientes, terminales.astype(np.float32)[:, None])
        return tuple(torch.from_numpy(array) for array in arrays)
