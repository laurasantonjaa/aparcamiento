"""
PPO con aceleración y dirección continuas en parking-v0.

Tema 7, parte 2 (t7_p12.pdf): GAE en las diapositivas 52-55,
actualización PPO en 68-73 y política gaussiana en 76-81.
"""


from functools import partial

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

import comun.entorno as entorno
import algoritmo2.ppo.curriculo as curriculo


# PPO utiliza aceleración y dirección continuas, entre -1 y 1.
crear_entorno = partial(entorno.crear_entorno, controles="continuos")


# Ajustes de la recompensa por progreso que se usa en el entrenamiento definitivo.
PESO_PROGRESO = 20.0
COSTE_PASO = 0.02
COSTE_CHOQUE = 10.0


class ActorCritico(nn.Module):
    """Reúne el actor que elige las acciones y el crítico que estima el valor del estado."""

    def __init__(self, ancho, *, relativo):
        """Crea las dos redes y los parámetros que controlan la exploración del actor."""
        super().__init__()
        # El actor recibe 12 valores y calcula la media de los dos mandos.
        self.actor = nn.Sequential(
            nn.Linear(12, ancho), nn.Tanh(), nn.Linear(ancho, ancho), nn.Tanh(), nn.Linear(ancho, 2)
        )
        # El crítico recibe esos mismos 12 valores y estima un único valor V del estado.
        self.critico = nn.Sequential(
            nn.Linear(12, ancho), nn.Tanh(), nn.Linear(ancho, ancho), nn.Tanh(), nn.Linear(ancho, 1)
        )
        # Aprendemos el logaritmo de la desviación típica de cada mando, igual para todos los estados.
        self.log_std = nn.Parameter(torch.full((2,), -0.9 if relativo else -0.5))
        if relativo:
            # Guardamos esta marca con el modelo para saber cómo preparar las observaciones en el test.
            self.register_buffer("observacion_relativa", torch.tensor(True))

    def codificar(self, observacion):
        """Prepara los 12 valores de entrada según el tipo de observación de la red."""
        codificador = curriculo.estado_relativo if hasattr(self, "observacion_relativa") else entorno.vector_estado
        return torch.from_numpy(codificador(observacion))

    def forward(self, estado):
        """Devuelve la distribución normal de las acciones y el valor estimado del estado."""
        # Limitamos el logaritmo de la desviación y aplicamos la exponencial para obtener una desviación positiva.
        distribucion = Normal(self.actor(estado), self.log_std.clamp(-5, 2).exp())
        return distribucion, self.critico(estado).squeeze(-1)


def log_probabilidad(distribucion, latente):
    """Calcula el logaritmo de la densidad de probabilidad de la acción tras aplicar tanh."""
    # tanh limita los mandos a [-1, 1] y cambia su densidad de probabilidad.
    # Corregimos el logaritmo y sumamos los correspondientes a aceleración y dirección.
    log_jacobiano = 2 * (np.log(2) - latente - F.softplus(-2 * latente))
    return (distribucion.log_prob(latente) - log_jacobiano).sum(dim=-1)


def ventajas_gae(deltas, finales, gamma, gae_lambda):
    """Calcula las ventajas de las acciones acumulando los errores de predicción del crítico."""
    # Una ventaja positiva indica que la acción fue mejor de lo esperado y una negativa, peor.
    ventajas = torch.empty(len(deltas))
    acumulada = 0.0
    # Recorremos las experiencias desde el final porque cada ventaja utiliza errores de pasos posteriores.
    for i in reversed(range(len(deltas))):
        # Cortamos la acumulación al acabar un episodio para que no se mezclen intentos distintos.
        acumulada = deltas[i] + gamma * gae_lambda * acumulada * (not finales[i])
        ventajas[i] = acumulada
    return ventajas


def entrenar(env, modelo, pasos, semilla, *, gamma, recompensa_progreso,
             normalizar_ventajas, bonus, validar_cada, kl_objetivo,
             al_validar=None, tasa_actor=3e-4, al_progresar=None):
    """Entrena PPO alternando la recogida de experiencias y la actualización de las dos redes."""
    # El optimizador del actor ajusta sus pesos y también log_std. El crítico usa otro optimizador.
    optimizador_actor = torch.optim.Adam(
        [*modelo.actor.parameters(), modelo.log_std], lr=tasa_actor
    )
    optimizador_critico = torch.optim.Adam(modelo.critico.parameters(), lr=3e-4)
    # Recogemos hasta 2048 pasos y hacemos 10 pasadas por el lote, en grupos de 64 experiencias.
    pasos_lote, tam_minilote, pasadas = 2048, 64, 10
    # Epsilon fija el intervalo de recorte de PPO. Lambda controla cuánto pesan los errores futuros en GAE.
    epsilon = 0.2
    gae_lambda = 0.95
    episodios_completados = exitos = 0
    obs, _ = env.reset(seed=semilla)
    if recompensa_progreso:
        aparcamiento = env.unwrapped
        # Medimos la cercanía inicial a la plaza para poder calcular cuánto mejora tras cada acción.
        puntuacion = aparcamiento.compute_reward(obs["achieved_goal"], obs["desired_goal"], {})
    # Evaluamos la política inicial para tener un punto de partida antes de aprender.
    if al_validar is not None:
        al_validar(0, modelo)
    for inicio in range(0, pasos, pasos_lote):
        estados, latentes, log_probs, valores, finales, deltas = [], [], [], [], [], []
        # Recogemos un lote de experiencias con la política actual, manteniendo fijos sus parámetros.
        with torch.no_grad():
            for _ in range(min(pasos_lote, pasos - inicio)):
                estado = modelo.codificar(obs)
                distribucion, valor = modelo(estado)
                # Muestreamos una acción y aplicamos tanh para enviarla al simulador.
                latente = distribucion.sample()
                siguiente, recompensa, terminado, truncado, info = env.step(latente.tanh().numpy())
                fin = terminado or truncado
                choque = fin and env.unwrapped.vehicle.crashed
                if recompensa_progreso:
                    puntuacion_siguiente = aparcamiento.compute_reward(
                        siguiente["achieved_goal"], siguiente["desired_goal"], {}
                    )
                    # Premia mejorar la posición y la orientación entre dos pasos y aplica un coste por paso.
                    recompensa = PESO_PROGRESO * (puntuacion_siguiente - puntuacion) - COSTE_PASO
                    if choque:
                        recompensa -= COSTE_CHOQUE
                if fin:
                    episodios_completados += 1
                    # Añadimos el bonus cuando el coche aparca sin chocar.
                    if info["is_success"] and not choque:
                        exitos += 1
                        recompensa += bonus
                # Si el episodio termina por éxito o choque, el valor futuro es cero.
                # Si solo se trunca por tiempo, todavía contamos el valor del estado siguiente.
                valor_siguiente = 0.0
                if not terminado:
                    valor_siguiente = modelo.critico(
                        modelo.codificar(siguiente)
                    ).item()
                # Calculamos el error de predicción del crítico, que se usa después para calcular las ventajas.
                deltas.append(recompensa + gamma * valor_siguiente - valor.item())
                # Guardamos la acción antes de tanh y su log-probabilidad para poder comparar políticas al actualizar.
                estados.append(estado)
                latentes.append(latente)
                log_probs.append(log_probabilidad(distribucion, latente))
                valores.append(valor)
                finales.append(fin)
                # Si el intento ha acabado, empezamos otro y seguimos llenando el mismo lote.
                obs = env.reset()[0] if fin else siguiente
                if recompensa_progreso:
                    puntuacion = (
                        aparcamiento.compute_reward(obs["achieved_goal"], obs["desired_goal"], {})
                        if fin else puntuacion_siguiente
                    )

        # GAE combina los errores de predicción. Sumamos el valor anterior para obtener el objetivo del crítico.
        ventajas = ventajas_gae(deltas, finales, gamma, gae_lambda)
        objetivos = ventajas + torch.stack(valores)
        estados = torch.stack(estados)
        latentes = torch.stack(latentes)
        log_probs = torch.stack(log_probs)
        if normalizar_ventajas:
            # Esta opción deja las ventajas con media cero y desviación típica cercana a uno.
            # El objetivo del crítico ya se ha calculado con las ventajas originales.
            ventajas = (ventajas - ventajas.mean()) / (ventajas.std(unbiased=False) + 1e-8)
        # Reutilizamos las experiencias del mismo lote varias veces, barajándolas en cada pasada.
        for _ in range(pasadas):
            detener = False
            for lote in torch.randperm(len(estados)).split(tam_minilote):
                distribucion, valor = modelo(estados[lote])
                # Calculamos cuánto ha cambiado la probabilidad de las acciones respecto a la política anterior.
                # Las log-probabilidades guardadas al recoger el lote sirven de referencia fija.
                log_ratio = log_probabilidad(distribucion, latentes[lote]) - log_probs[lote]
                # Si el cociente es mayor que uno, la política actual da más peso a esa acción.
                ratio = log_ratio.exp()
                if kl_objetivo is not None:
                    # Estimamos cuánto ha cambiado la política con KL y detenemos el ajuste del lote si supera el límite.
                    kl = (ratio.detach() - 1 - log_ratio.detach()).mean()
                    if kl > 1.5 * kl_objetivo:
                        detener = True
                        break
                ventaja = ventajas[lote]
                # Calculamos el objetivo original y otro con ratio limitado a [1 - epsilon, 1 + epsilon].
                # Tomamos el menor para limitar el incentivo a hacer cambios grandes en la política.
                recortado = ratio.clamp(1 - epsilon, 1 + epsilon) * ventaja
                # El signo negativo permite maximizar el objetivo del actor usando un optimizador que minimiza.
                perdida_actor = -torch.minimum(ratio * ventaja, recortado).mean()
                # El crítico intenta acercar su predicción al valor objetivo calculado antes.
                perdida_critico = F.mse_loss(valor, objetivos[lote])
                if not (torch.isfinite(perdida_actor) and torch.isfinite(perdida_critico)):
                    raise RuntimeError("La pérdida de PPO dejó de ser finita.")
                optimizador_actor.zero_grad()
                perdida_actor.backward()
                # Limitamos la norma de los gradientes para evitar ajustes demasiado grandes.
                nn.utils.clip_grad_norm_([*modelo.actor.parameters(), modelo.log_std], 0.5)
                optimizador_actor.step()

                optimizador_critico.zero_grad()
                perdida_critico.backward()
                nn.utils.clip_grad_norm_(modelo.critico.parameters(), 0.5)
                optimizador_critico.step()
            if detener:
                break
        completados = min(inicio + pasos_lote, pasos)
        # Validamos al acabar el lote si corresponde al intervalo elegido o al último paso.
        validar = al_validar is not None and (completados % validar_cada == 0 or completados == pasos)
        if al_progresar is not None:
            al_progresar(completados, exitos, episodios_completados, validar or completados == pasos)
        if validar:
            al_validar(completados, modelo)



@torch.no_grad()
def evaluar(env, modelo, semillas, *, vista=None):
    """Prueba la política entrenada o una política aleatoria en los escenarios indicados."""
    episodios = []
    for semilla in semillas:
        # Fijamos el escenario y la semilla de las acciones aleatorias para poder repetir los intentos.
        obs, _ = env.reset(seed=semilla)
        env.action_space.seed(semilla)
        retorno = 0.0
        pasos = 0
        if vista is not None:
            vista.mostrar(env)
        while True:
            if modelo is None:
                accion = env.action_space.sample()
            else:
                # En el test usamos directamente la media del actor y aplicamos tanh.
                accion = modelo.actor(modelo.codificar(obs)).tanh().numpy()
            obs, recompensa, terminado, truncado, info = env.step(accion)
            # La evaluación usa la recompensa original, también si se prueba un entorno con currículo.
            retorno += info.get("recompensa_original", recompensa)
            pasos += 1
            if vista is not None:
                vista.mostrar(env)
            if terminado or truncado:
                choque = bool(env.unwrapped.vehicle.crashed)
                episodios.append({
                    "semilla": semilla,
                    "pasos": pasos,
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
