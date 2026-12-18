"""SAC con ajuste de entropía y memoria HER para parking-v0."""

import json
import math
from copy import deepcopy
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

import comun.entorno as entorno


# SAC utiliza aceleración y dirección continuas, entre -1 y 1.
crear_entorno = partial(entorno.crear_entorno, controles="continuos")


# Cada grupo tiene seis valores. Este orden permite identificar las metas al aplicar HER.
CLAVES_ESTADO = ("achieved_goal", "desired_goal", "observation")


def codificar(obs):
    """Junta la meta alcanzada, la meta deseada y la observación del coche en un vector de 18 valores."""
    return np.concatenate([obs[clave] for clave in CLAVES_ESTADO], dtype=np.float32)


def capas_ocultas(entradas, capas):
    """Construye las capas ocultas con una activación ReLU después de cada una."""
    modulos = []
    for ancho in capas:
        modulos.extend((nn.Linear(entradas, ancho), nn.ReLU()))
        entradas = ancho
    return nn.Sequential(*modulos)


class Actor(nn.Module):
    """Genera una distribución normal para las acciones y las limita al intervalo [-1, 1]."""

    def __init__(self, entradas, acciones, capas):
        """Crea las capas del actor y las salidas que definen la distribución de las acciones."""
        super().__init__()
        self.tronco = capas_ocultas(entradas, capas)
        # Para cada mando, la red calcula una media y el logaritmo de su desviación típica.
        self.media = nn.Linear(capas[-1], acciones)
        self.log_std = nn.Linear(capas[-1], acciones)

    def distribucion(self, estado):
        """Devuelve la distribución normal de las acciones para el estado recibido."""
        rasgos = self.tronco(estado)
        # Limitamos el logaritmo de la desviación para evitar valores extremos.
        # La exponencial lo convierte en una desviación positiva.
        return Normal(self.media(rasgos), self.log_std(rasgos).clamp(-20, 2).exp())

    def muestrear(self, estado):
        """Muestrea una acción y devuelve el logaritmo de su densidad de probabilidad."""
        distribucion = self.distribucion(estado)
        # rsample permite calcular los gradientes del actor a través de la acción muestreada.
        latente = distribucion.rsample()
        # tanh limita la acción a [-1, 1] y cambia su densidad de probabilidad.
        # Corregimos el logaritmo para tener en cuenta esa transformación.
        log_jacobiano = 2 * (math.log(2) - latente - F.softplus(-2 * latente))
        # Sumamos los logaritmos de la aceleración y la dirección para obtener un único valor.
        log_prob = (distribucion.log_prob(latente) - log_jacobiano).sum(dim=-1, keepdim=True)
        return latente.tanh(), log_prob

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        """Devuelve los dos mandos que se enviarán al entorno."""
        estado = torch.from_numpy(codificar(obs))
        distribucion = self.distribucion(estado)
        # Durante el test usamos la media y durante el entrenamiento muestreamos una acción.
        latente = distribucion.mean if deterministic else distribucion.sample()
        return latente.tanh().numpy(), None


class Criticos(nn.Module):
    """Estima el valor Q de un par estado-acción mediante dos redes independientes."""

    def __init__(self, entradas, acciones, capas):
        """Crea dos críticos con la misma arquitectura y pesos propios."""
        super().__init__()
        # Cada crítico recibe el estado y la acción juntos y devuelve un solo valor Q.
        self.q1 = nn.Sequential(capas_ocultas(entradas + acciones, capas), nn.Linear(capas[-1], 1))
        self.q2 = nn.Sequential(capas_ocultas(entradas + acciones, capas), nn.Linear(capas[-1], 1))

    def forward(self, estado, accion):
        """Calcula las dos estimaciones de Q para el estado y la acción recibidos."""
        entrada = torch.cat((estado, accion), dim=-1)
        return self.q1(entrada), self.q2(entrada)


class SAC:
    """Reúne las redes de SAC y se encarga de actualizarlas durante el entrenamiento."""

    def __init__(self, entradas, acciones, capas, *, tasa, gamma, tau, alfa_inicial):
        """Inicializa el actor, los críticos, los críticos objetivo y sus optimizadores."""
        self.actor = Actor(entradas, acciones, capas)
        self.criticos = Criticos(entradas, acciones, capas)
        # Creamos una copia independiente de los dos críticos para calcular los valores objetivo.
        self.objetivo = deepcopy(self.criticos).requires_grad_(False)
        # Ajustamos el logaritmo de alfa para que su exponencial siempre sea positiva.
        self.log_alfa = nn.Parameter(torch.tensor(math.log(alfa_inicial), dtype=torch.float32))
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=tasa)
        self.opt_criticos = torch.optim.Adam(self.criticos.parameters(), lr=tasa)
        self.opt_alfa = torch.optim.Adam([self.log_alfa], lr=tasa)
        # Usamos el negativo del número de mandos como entropía objetivo (-2 en este entorno).
        self.entropia_objetivo = -acciones
        self.gamma = gamma
        self.tau = tau

    def actualizar(self, lote):
        """Ajusta los críticos, el actor, alfa y los críticos objetivo con un lote de experiencias."""
        estado, accion, recompensa, siguiente, terminado = lote
        # Calculamos alfa sin gradientes para usarla en las pérdidas de los críticos y del actor.
        alfa = self.log_alfa.detach().exp()

        with torch.no_grad():
            # El actor actual muestrea una acción para cada estado siguiente.
            accion_sig, log_prob_sig = self.actor.muestrear(siguiente)
            # Tomamos el menor de los dos valores Q objetivo para reducir la sobreestimación.
            q_sig = torch.minimum(*self.objetivo(siguiente, accion_sig))
            # Sumamos la recompensa y el valor futuro con el término de entropía y el descuento.
            # Si la transición termina, solo se cuenta la recompensa inmediata.
            objetivo = recompensa + self.gamma * (1 - terminado) * (q_sig - alfa * log_prob_sig)

        # Los dos críticos comparan sus estimaciones con el mismo valor objetivo y se ajustan.
        q1, q2 = self.criticos(estado, accion)
        perdida_q = F.mse_loss(q1, objetivo) + F.mse_loss(q2, objetivo)
        self.opt_criticos.zero_grad(set_to_none=True)
        perdida_q.backward()
        self.opt_criticos.step()

        # El actor recibe el gradiente de Q a través de la acción, con los pesos de los críticos fijos.
        self.criticos.requires_grad_(False)
        accion_actor, log_prob = self.actor.muestrear(estado)
        q_actor = torch.minimum(*self.criticos(estado, accion_actor))
        # Buscamos acciones con un Q alto y favorecemos la variedad de la política con alfa.
        perdida_actor = (alfa * log_prob - q_actor).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        perdida_actor.backward()
        self.opt_actor.step()
        self.criticos.requires_grad_(True)

        # Ajustamos alfa según la diferencia entre la entropía de la política y la entropía objetivo.
        # Si la entropía es baja, alfa aumenta. Si es alta, alfa disminuye.
        perdida_alfa = -(self.log_alfa * (log_prob.detach() + self.entropia_objetivo)).mean()
        self.opt_alfa.zero_grad(set_to_none=True)
        perdida_alfa.backward()
        self.opt_alfa.step()

        with torch.no_grad():
            # Los críticos objetivo se acercan poco a poco a los principales según tau (un 1 % con tau = 0,01).
            for destino, origen in zip(self.objetivo.parameters(), self.criticos.parameters()):
                destino.lerp_(origen, self.tau)
        return perdida_q.detach(), perdida_actor.detach(), self.log_alfa.detach().exp()


class Memoria:
    """Guarda las experiencias y permite reutilizarlas con otras metas mediante HER."""

    def __init__(self, capacidad, entradas, acciones, entorno, rng):
        """Reserva espacio para todas las experiencias del entrenamiento."""
        self.estados = np.empty((capacidad, entradas), dtype=np.float32)
        self.siguientes = np.empty_like(self.estados)
        self.acciones = np.empty((capacidad, acciones), dtype=np.float32)
        self.recompensas = np.empty(capacidad, dtype=np.float32)
        self.terminales = np.empty(capacidad, dtype=np.bool_)
        self.choques = np.empty(capacidad, dtype=np.bool_)
        # Guardamos dónde acaba el episodio al que pertenece cada transición.
        self.fin_episodio = np.empty(capacidad, dtype=np.intp)
        ancho_meta = entorno.observation_space["achieved_goal"].shape[0]
        # Identificamos qué partes del vector contienen la meta alcanzada y la deseada.
        self.lograda = slice(0, ancho_meta)
        self.deseada = slice(ancho_meta, 2 * ancho_meta)
        self.entorno = entorno.unwrapped
        self.rng = rng
        self.total = 0
        # Número de experiencias que pertenecen a episodios que ya han acabado.
        self.completas = 0

    def guardar(self, estado, accion, recompensa, siguiente, terminado, truncado, choque):
        """Guarda una experiencia y, si el episodio acaba, marca el límite de ese episodio."""
        indice = self.total
        self.estados[indice] = estado
        self.siguientes[indice] = siguiente
        self.acciones[indice] = accion
        self.recompensas[indice] = recompensa
        # Conservamos el valor futuro si el episodio solo se ha truncado por tiempo.
        self.terminales[indice] = terminado
        self.choques[indice] = choque
        self.total += 1
        if terminado or truncado:
            # Todas las experiencias de este episodio comparten el mismo límite final.
            self.fin_episodio[self.completas:self.total] = self.total
            self.completas = self.total

    def muestrear(self, tamano, metas_por_original):
        """Prepara un lote de experiencias originales y otras con metas nuevas de HER."""
        # Calculamos cuántas experiencias tendrán una meta nueva (aproximadamente el 80 % con 4).
        # HER solo usa episodios completos para poder elegir estados posteriores del mismo intento.
        virtuales = metas_por_original * tamano // (metas_por_original + 1) if self.completas else 0
        # Primero sorteamos las experiencias de HER y después las originales, de toda la memoria.
        indices = np.concatenate((
            self.rng.integers(self.completas, size=virtuales) if virtuales else np.empty(0, dtype=np.intp),
            self.rng.integers(self.total, size=tamano - virtuales),
        ))
        # Al seleccionar por índices obtenemos copias en las que podemos cambiar las metas del lote.
        estados = self.estados[indices]
        siguientes = self.siguientes[indices]
        recompensas = self.recompensas[indices]
        terminales = self.terminales[indices]
        if virtuales:
            relabel = indices[:virtuales]
            # Elegimos una transición entre la actual y la última de su mismo episodio.
            futuros = self.rng.integers(relabel, self.fin_episodio[relabel])
            # Usamos la meta alcanzada después de esa acción, que puede ser la actual o una posterior.
            metas = self.siguientes[futuros, self.lograda]
            # Cambiamos la meta deseada tanto en el estado inicial como en el siguiente del lote.
            estados[:virtuales, self.deseada] = metas
            siguientes[:virtuales, self.deseada] = metas
            logrado = siguientes[:virtuales, self.lograda]
            # Recalculamos la recompensa según la nueva meta y conservamos la penalización por choque.
            cercania = self.entorno.compute_reward(logrado, metas, {})
            choques = self.choques[relabel]
            config = self.entorno.config
            recompensas[:virtuales] = cercania + config["collision_reward"] * choques
            # La transición termina si el coche chocó o alcanzó la meta nueva.
            terminales[:virtuales] = choques | (cercania > -config["success_goal_reward"])

        # Convertimos las experiencias en tensores y damos forma de columna a recompensas y terminales.
        arrays = (estados, self.acciones[indices], recompensas[:, None],
                  siguientes, terminales.astype(np.float32)[:, None])
        return tuple(torch.from_numpy(array) for array in arrays)


def evaluar_modelo(env, modelo, semillas, *, vista=None, al_reiniciar=None):
    """Prueba un modelo en los escenarios indicados y recoge el resultado de cada episodio."""
    episodios = []
    for semilla in semillas:
        obs, _ = env.reset(seed=semilla)
        if al_reiniciar is not None:
            al_reiniciar(semilla)
        if vista is not None:
            vista.mostrar(env)
        retorno = 0.0
        pasos = 0
        while True:
            # El actor de SAC usa la media de la distribución durante la evaluación.
            accion, _ = modelo.predict(obs, deterministic=True)
            obs, recompensa, terminado, truncado, info = env.step(accion)
            retorno += float(recompensa)
            pasos += 1
            if vista is not None:
                vista.mostrar(env)
            if terminado or truncado:
                break
        choque = bool(info["crashed"])
        episodios.append({"semilla": semilla, "pasos": pasos, "retorno": retorno,
                          "exito": bool(info["is_success"]) and not choque, "choque": choque})
    return episodios


def resumir(episodios):
    """Calcula las métricas de los episodios, con los éxitos, choques, retornos y tiempos agotados."""
    retornos = [ep["retorno"] for ep in episodios]
    return {
        "exitos": sum(ep["exito"] for ep in episodios),
        "choques": sum(ep["choque"] for ep in episodios),
        "agotados": sum(not (ep["exito"] or ep["choque"]) for ep in episodios),
        "retorno_medio": float(np.mean(retornos)),
        "retorno_desviacion": float(np.std(retornos)),
        "episodios": episodios,
    }


def guardar_json(ruta, datos):
    """Guarda los datos de un experimento en un archivo JSON."""
    ruta.write_text(json.dumps(datos, indent=2, allow_nan=False) + "\n", encoding="utf-8")
