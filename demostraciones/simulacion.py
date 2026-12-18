"""Funciones comunes para probar el aparcamiento de forma aleatoria o manual."""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import comun.entorno as entorno


def mostrar_aleatorio(controles, accion_neutra, ruta_captura=None):
    """Prueba 100 acciones al azar y permite guardar una imagen sin abrir una ventana."""
    captura = ruta_captura is not None
    with entorno.crear_entorno(
        render_mode="rgb_array" if captura else "human",
        offscreen_rendering=captura,
        controles=controles,
    ) as env:
        # Fijamos la situación inicial del coche, la plaza y las primeras acciones aleatorias.
        env.reset(seed=7)
        env.action_space.seed(7)
        print("Acciones:", env.action_space, flush=True)
        print("Demostración de acciones aleatorias.", flush=True)

        try:
            if captura:
                # Aplicamos una acción sin aceleración ni giro para capturar el escenario inicial.
                env.step(accion_neutra)
                from PIL import Image

                ruta_captura.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(env.render()).save(ruta_captura)
            else:
                print("La ventana se cerrará tras 100 decisiones o al pulsar su X.", flush=True)

            for _ in range(100):
                if not captura and env.unwrapped.done:
                    break
                # El simulador sortea una acción según el tipo de control elegido.
                accion = env.action_space.sample()
                if captura:
                    assert env.action_space.contains(accion)
                obs, _, terminado, truncado, _ = env.step(accion)
                if captura:
                    assert env.observation_space.contains(obs)

                # Empezamos otro intento si el episodio termina o se agota el tiempo.
                if terminado or truncado:
                    env.reset()

            if captura:
                print(f"100 pasos comprobados. Imagen guardada en {ruta_captura}", flush=True)
        except KeyboardInterrupt:
            pass


def mostrar_manual(controles, leer_accion, accion_inicial):
    """Permite intentar aparcar con el teclado hasta cerrar la ventana."""
    import pygame

    with entorno.crear_entorno(render_mode="human", controles=controles) as env:
        env.reset()
        accion = accion_inicial
        retorno = 0.0
        print("Flechas: arriba acelera, abajo aplica aceleración negativa, "
              "izquierda y derecha giran. Puedes combinar dos flechas.", flush=True)

        while not env.unwrapped.done:
            if pygame.event.get(pygame.QUIT):
                break

            # La función recibida convierte las teclas en una acción discreta o continua.
            accion = leer_accion(accion)
            _, recompensa, terminado, truncado, info = env.step(accion)
            retorno += recompensa
            if env.unwrapped.done:
                break

            if terminado or truncado:
                exito = "sí" if info["is_success"] and not info["crashed"] else "no"
                print(f"Fin del intento | retorno = {retorno:.2f} | aparcado = {exito}",
                      flush=True)
                # Al empezar otro intento, volvemos a dejar los mandos en reposo.
                env.reset()
                accion = accion_inicial
                retorno = 0.0
