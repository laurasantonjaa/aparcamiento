"""Red Q, entrenamiento y evaluación del DQN de aparcamiento."""

import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import comun.entorno as entorno



def vector_estado_dqn(obs, estado_relativo):
    """Si estado relativo es True, añade las diferencias de posición y orientación en los ejes del coche."""
    estado = entorno.vector_estado(obs)
    if not estado_relativo:
        # Devolvería 12 elementos
        return estado

    dx, dy = estado[6:8] - estado[:2]
    cos_coche, sin_coche = estado[4:6]
    cos_plaza, sin_plaza = estado[10:12]
    relativo = (
        cos_coche * dx + sin_coche * dy,
        -sin_coche * dx + cos_coche * dy,
        cos_coche * cos_plaza + sin_coche * sin_plaza,
        cos_coche * sin_plaza - sin_coche * cos_plaza,
    )
    # Devolvería 16 elementos
    return np.concatenate((estado, relativo), dtype=np.float32)


def crear_red(num_entradas, num_acciones, capas_intermedias):
    """
    Crea la red que estima un valor Q por acción.
    Recibe 12 o 16 números según estado relativo y devuelve 9 valores Q.
    """
    # Comprobamos que el parámetro de capas intermedias sea entero.
    if isinstance(capas_intermedias, int):
        capas_intermedias = (capas_intermedias,)

    # Para cada capa intermedia, añadimos una capa lineal seguida de ReLU.
    capas = []
    for unidades in capas_intermedias:
        capas.append(nn.Linear(num_entradas, unidades))
        # ReLU convierte en cero los valores negativos de la capa intermedia.
        capas.append(nn.ReLU())
        # Para que la siguiente capa reciba tantos valores como la anterior produzca.
        num_entradas = unidades
    # La última capa da un valor Q por acción, que también puede ser negativo.
    capas.append(nn.Linear(num_entradas, num_acciones))
    return nn.Sequential(*capas) # Reúne todas las capas y las aplica en orden.


@torch.no_grad()
def accion_voraz(red, estado):
    """Devuelve el número de la acción con mayor valor Q para el estado."""
    # Convertimos el estado en un tensor y calculamos los 9 valores Q.
    valores = red(torch.from_numpy(estado))
    # Devolvemos la posición de la puntuación más alta.
    return valores.argmax().item()


def actualizar(red, objetivo, optimizador, lote, gamma):
    """Ajusta la red principal con un lote de experiencias y devuelve la pérdida."""
    # Agrupamos los datos de los lotes por tipo: estados, acciones, recompensas, etc.
    estados, acciones, recompensas, siguientes, terminales = zip(*lote)
    # Colocamos los estados anteriores a la acción en una tabla con una fila por experiencia.
    estados = torch.from_numpy(np.stack(estados))
    siguientes = torch.from_numpy(np.stack(siguientes))
    acciones = torch.tensor(acciones, dtype=torch.long)
    recompensas = torch.tensor(recompensas, dtype=torch.float32)
    no_terminal = ~torch.tensor(terminales, dtype=torch.bool)

    # La red principal predice un valor Q por acción para cada estado del lote.
    valores = red(estados)
    elegidos = valores[torch.arange(len(lote)), acciones]

    with torch.no_grad():
        # Para cada experiencia, guardamos el mayor Q desde el estado siguiente.
        mejores = objetivo(siguientes).max(dim=1).values
        # Contamos el valor futuro si el paso no fue terminal, aunque se agotara el tiempo.
        esperado = recompensas + gamma * no_terminal * mejores

    # Comparamos el Q de la acción tomada con el valor esperado y ajustamos la red.
    perdida = F.mse_loss(elegidos, esperado)
    optimizador.zero_grad()
    perdida.backward()
    optimizador.step() # Ajustamos los pesos
    return perdida.item()


def entrenar(params, *, al_validar=None, al_progresar=None):
    """Entrena el DQN y devuelve la red, el número de ajustes y la última pérdida."""
    # Obtenemos los ajustes del entrenamiento.
    pasos = params["pasos"]
    semilla = params["semilla"]
    estado_relativo = params.get("estado_relativo", False)
    epsilon_inicial = params["epsilon_inicial"]
    epsilon_final = params["epsilon_final"]
    # Creamos el generador que se usa para explorar.
    rng = random.Random(semilla)
    torch.manual_seed(semilla)
    # Cuando la memoria de experiencias se llena, cada nueva desplaza a la más antigua.
    memoria = deque(maxlen=params["tam_memoria"])
    tam_lote = params["tam_lote"]
    actualizaciones = 0
    perdida = float("nan")
    episodios = 0
    exitos = 0

    # Preparamos el simulador y las redes.
    with entorno.crear_entorno() as env:
        # Fijamos la penalización por choque
        env.unwrapped.config["collision_reward"] = params["penalizacion_choque"]
        # Iniciamos el primer episodio y devolvemos la observación inicial.
        obs, _ = env.reset(seed=semilla)
        # Preparamos el estado y consultamos cuántas acciones hay.
        estado = vector_estado_dqn(obs, estado_relativo)
        num_acciones = int(env.action_space.n)
        # Creamos la red principal con esos tamaños.
        red = crear_red(estado.size, num_acciones, params["hidden_layer_sizes"])
        # Hacemos una copia independiente de la red para usarla como red objetivo.
        objetivo = deepcopy(red).requires_grad_(False)
        optimizador = torch.optim.Adam(red.parameters(), lr=params["learning_rate_init"])
        if al_validar is not None:
            al_validar(0, red)

        # Empezamos a entrenar (cada repetición es una decisión del coche).
        for paso in range(1, pasos + 1):
            # Reducimos la exploración linealmente durante el entrenamiento.
            progreso = (paso - 1) / max(1, pasos - 1)
            epsilon = epsilon_inicial - (epsilon_inicial - epsilon_final) * progreso
            if rng.random() < epsilon:
                accion = rng.randrange(num_acciones)  # Exploramos.
            else:
                accion = accion_voraz(red, estado)  # Aprovechamos lo aprendido.

            # Ejecutamos la acción y preparamos el estado al que llegó el coche.
            obs, recompensa, terminado, truncado, info = env.step(accion)
            siguiente = vector_estado_dqn(obs, estado_relativo)
            # Guardamos la experiencia.
            memoria.append((estado, accion, recompensa, siguiente, terminado))

            # Cuando hay suficientes experiencias, sorteamos un lote y ajustamos la red.
            if len(memoria) >= tam_lote:
                lote = rng.sample(memoria, tam_lote)
                perdida = actualizar(red, objetivo, optimizador, lote, gamma=params["gamma"])
                actualizaciones += 1
                # Renovamos la red objetivo con la frecuencia elegida.
                if actualizaciones % params["frecuencia_red_objetivo"] == 0:
                    objetivo.load_state_dict(red.state_dict())

            # Si el episodio acaba, preparamos el estado inicial del siguiente.
            if terminado or truncado:
                episodios += 1
                exitos += int(info["is_success"] and not info["crashed"])
                obs, _ = env.reset() # empieza un nuevo intento (episodio)
                siguiente = vector_estado_dqn(obs, estado_relativo)
            estado = siguiente

            # Ajustamos la validación y el progreso.
            validar = al_validar is not None and (paso % params["validar_cada"] == 0 or paso == pasos)
            if al_progresar is not None and (paso == 1 or paso % 2048 == 0 or validar or paso == pasos):
                al_progresar(paso, exitos, episodios, validar or paso == pasos)
            if validar:
                al_validar(paso, red)

    return red, actualizaciones, perdida


def evaluar(politica, semillas, diagnostico=False, *, estado_relativo=False,
            penalizacion_choque, detalle=False, vista=None):
    """Mide cómo se comporta una política en una serie de intentos de aparcamiento en los mismos escenarios."""
    resultados = []
    con_vista = vista is not None and vista.activa
    with entorno.crear_entorno("rgb_array", offscreen_rendering=True) if con_vista else entorno.crear_entorno() as env:
        env.unwrapped.config["collision_reward"] = penalizacion_choque
        # Hacemos un episodio por semilla para repetir los escenarios iniciales con cada agente.
        for semilla in semillas:
            obs, _ = env.reset(seed=semilla)
            # La política aleatoria usa este generador para elegir sus acciones.
            rng = random.Random(semilla)
            retorno = 0.0
            conteo = [0] * env.action_space.n
            if con_vista:
                vista.mostrar(env)
            terminado = truncado = False
            # Movemos el coche hasta que acabe el intento.
            while not (terminado or truncado):
                # La política elige la acción y el simulador devuelve su recompensa.
                estado = vector_estado_dqn(obs, estado_relativo)
                accion = politica(estado, rng, int(env.action_space.n))
                conteo[accion] += 1
                obs, recompensa, terminado, truncado, info = env.step(accion)
                retorno += recompensa
                if con_vista:
                    vista.mostrar(env)
            choque = bool(info["crashed"])
            exito = bool(info["is_success"]) and not choque
            # Si se pidió diagnóstico:
            if diagnostico:
                frecuente = int(np.argmax(conteo))
                resultado = "aparcó" if exito else "no aparcó"
                print(
                    f"Semilla {semilla} | {resultado} | retorno = {retorno:.2f} | "
                    f"acción más usada = {frecuente} ({conteo[frecuente]}/{sum(conteo)} pasos)",
                    flush=True,
                )
            # Guardamos la suma de recompensas y si el coche consiguió aparcar sin chocar.
            if detalle:
                resultados.append({"semilla": semilla, "pasos": sum(conteo), "retorno": float(retorno),
                                   "exito": exito, "choque": choque})
            else:
                resultados.append((retorno, exito))
    return resultados


def politica_aleatoria(estado, rng, num_acciones):
    """Elige al azar una de las acciones disponibles."""
    return rng.randrange(num_acciones)


def politica_dqn(red, estado, rng, num_acciones):
    """Elige la acción con mayor valor Q según la red entrenada."""
    return accion_voraz(red, estado)


def mostrar_episodio(red, semilla, render_mode="human", *, estado_relativo=False,
                     penalizacion_choque):
    """Reproduce un intento de aparcamiento con una red ya entrenada."""
    with entorno.crear_entorno(render_mode=render_mode) as env:
        env.unwrapped.config["collision_reward"] = penalizacion_choque
        # Usamos la semilla para reproducir la situación inicial del episodio.
        obs, _ = env.reset(seed=semilla)
        terminado = truncado = False
        retorno = 0.0
        # Conducimos hasta que termine el episodio o se cierre la ventana.
        while not (terminado or truncado or env.unwrapped.done):
            accion = accion_voraz(red, vector_estado_dqn(obs, estado_relativo))
            obs, recompensa, terminado, truncado, info = env.step(accion)
            retorno += recompensa
        # Mostramos el resultado si el simulador llegó al final del episodio.
        if terminado or truncado:
            print(f"Episodio visual | retorno = {retorno:.2f} | "
                  f"éxito = {bool(info['is_success']) and not bool(info['crashed'])}")


