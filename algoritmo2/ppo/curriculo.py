"""Entrenamiento gradual para aprender a aparcar con una política aleatoria inicial."""

from collections import deque

import gymnasium as gym
import numpy as np


# Ángulo máximo inicial respecto a la plaza, en grados, para cada nivel del currículo de giro.
GIROS_CURRICULO = (15, 25, 40, 55, 70)


def estado_relativo(obs):
    """Prepara 12 valores con datos de posición, orientación y velocidad del coche respecto a la plaza."""
    coche, plaza = obs["observation"], obs["desired_goal"]
    # Creamos un eje en la dirección de la plaza y otro perpendicular a él.
    eje = plaza[4:6]
    lateral = np.array([-eje[1], eje[0]])
    # Calculamos el desplazamiento desde la plaza hacia el coche y cambiamos su escala.
    distancia = (coche[:2] - plaza[:2]) * 5
    rumbo = coche[4:6]
    velocidad = coche[2:4]
    # Proyectamos la distancia y el rumbo del coche sobre los ejes de la plaza.
    # Añadimos su velocidad hacia delante y algunos datos absolutos de posición y orientación.
    return np.array([
        distancia @ eje, distancia @ lateral, rumbo @ eje, rumbo @ lateral,
        velocidad @ rumbo, coche[0] * 4, coche[1] * 4, *rumbo, *eje, plaza[0] * 4,
    ], dtype=np.float32)


def potencial(obs):
    """Calcula una puntuación que mejora cuando el coche se acerca y se alinea con la plaza."""
    x, y, alineacion, *_ = estado_relativo(obs)
    distancia = np.hypot(x, y)
    # Damos más importancia a la orientación según el coche se acerca a la plaza.
    return -float(distancia + 0.6 * (1 - alineacion) * np.exp(-distancia))


def error_orientacion(obs):
    """Mide la diferencia de orientación del coche respecto a la plaza."""
    rumbo = obs["observation"][4:6]
    rumbo_plaza = obs["desired_goal"][4:6]
    # El error vale cero si miran en la misma dirección y aumenta al desalinearse.
    return 1.0 - float(np.clip(rumbo @ rumbo_plaza, -1.0, 1.0))


class AparcamientoGradual(gym.Wrapper):
    """Amplía la distancia y el giro iniciales según el éxito de los últimos episodios."""

    def __init__(self, env, *, giros=None, peso_orientacion=0.0):
        """Prepara el currículo empezando por el nivel más sencillo."""
        super().__init__(env)
        self.giros = giros
        self.peso_orientacion = peso_orientacion
        self.nivel = 0
        # El currículo de distancia tiene 11 niveles. El de giro tiene un nivel por ángulo.
        self.ultimo_nivel = 10 if giros is None else len(giros) - 1
        # Conservamos los resultados de los últimos 40 episodios del nivel actual.
        self.resultados = deque(maxlen=40)

    def reset(self, *, seed=None, options=None):
        """Inicia un intento y adapta la posición y el giro iniciales al nivel de dificultad."""
        obs, info = super().reset(seed=seed, options=options)
        aparcamiento = self.unwrapped
        coche = aparcamiento.vehicle
        rng = aparcamiento.np_random
        # En el currículo de distancia aparecen cada vez más situaciones iniciales originales.
        if self.giros is not None or (self.nivel < 10 and rng.random() >= 0.02 * self.nivel):
            dificultad = self.nivel / 10 if self.giros is None else 0
            meta = coche.goal
            eje = np.array([np.cos(meta.heading), np.sin(meta.heading)])
            lateral = np.array([-eje[1], eje[0]])
            # Buscamos una posición fácil entre 4 y 7 metros de la plaza, con una pequeña desviación lateral.
            cerca = meta.position - rng.uniform(4.0, 7.0) * eje
            cerca += rng.uniform(-1.0, 1.0) * lateral
            # En el currículo de distancia nos acercamos a la posición inicial original del simulador.
            coche.position = (1 - dificultad) * cerca + dificultad * coche.position
            # En la variante de giro mantenemos la distancia fácil y aumentamos el ángulo máximo.
            giro = 0.25 + dificultad * np.pi if self.giros is None else np.deg2rad(self.giros[self.nivel])
            # Elegimos al azar la orientación inicial dentro de ese margen respecto a la plaza.
            coche.heading = meta.heading + rng.uniform(-giro, giro)
            # Actualizamos el coche y su observación después de cambiar su situación inicial.
            coche.on_state_update()
            obs = aparcamiento.observation_type.observe()
        # Guardamos las puntuaciones iniciales para medir la mejora después de cada maniobra.
        self.potencial_anterior = potencial(obs)
        if self.peso_orientacion:
            self.error_anterior = error_orientacion(obs)
        self.pasos = 0
        return obs, info

    def step(self, action):
        """Aplica una acción, calcula la recompensa del currículo y revisa el nivel de dificultad."""
        obs, original, terminado, truncado, info = self.env.step(action)
        self.pasos += 1
        choque = self.unwrapped.vehicle.crashed
        exito = bool(info["is_success"]) and not choque
        actual = potencial(obs)
        # Premia mejorar la puntuación y acercarse a la plaza, con penalizaciones por paso y choque.
        recompensa = 5 * (actual - self.potencial_anterior) + 0.08 * actual - 0.015
        recompensa -= 5 * choque
        self.potencial_anterior = actual
        if self.peso_orientacion:
            error = error_orientacion(obs)
            # Añadimos una recompensa si mejora la orientación y una penalización si empeora.
            recompensa += self.peso_orientacion * (self.error_anterior - error)
            self.error_anterior = error
        # El currículo limita cada intento a 100 decisiones.
        truncado = truncado or (not terminado and self.pasos >= 100)
        # Cuando aparca al menos 30 veces de los últimos 40 intentos, subimos un nivel.
        if (terminado or truncado) and self.nivel < self.ultimo_nivel:
            self.resultados.append(exito)
            if len(self.resultados) == self.resultados.maxlen and sum(self.resultados) >= 30:
                self.nivel += 1
                self.resultados.clear()
                print(f"Currículo PPO | nivel {self.nivel}/{self.ultimo_nivel}", flush=True)
        # Guardamos también la recompensa original del simulador para poder usarla al evaluar.
        return obs, recompensa, terminado, truncado, {**info, "recompensa_original": original}
