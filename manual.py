"""Control del aparcamiento con las flechas del teclado."""

import pygame

from entorno import crear_entorno


def leer_accion():
    """Convierte las flechas pulsadas en una de las nueve acciones."""
    teclas = pygame.key.get_pressed()
    aceleracion = int(teclas[pygame.K_UP]) - int(teclas[pygame.K_DOWN])
    giro = int(teclas[pygame.K_RIGHT]) - int(teclas[pygame.K_LEFT])

    # Hay tres giros posibles por cada nivel de aceleración.
    # El primer término elige el grupo y el segundo el giro dentro del grupo.

    # Número de acción según la aceleración y el giro:
    #
    # Aceleración    Giro -1    Giro 0    Giro +1
    #     -1            0          1         2
    #      0            3          4         5
    #     +1            6          7         8
    return 3 * (aceleracion + 1) + (giro + 1)


def main():
    # Abrimos el entorno de aparcamiento (parking-v0).
    with crear_entorno(render_mode="human") as env:
        # Iniciamos el primer intento.
        env.reset()
        # Ponemos a 0 la suma de las recompensas.
        retorno = 0.0
        print("Flechas: arriba acelera, abajo aplica aceleración negativa, "
              "izquierda y derecha giran. Puedes combinar dos flechas.", flush=True)

        # Repetimos mientras el simulador siga abierto.
        # Al pulsar X, salimos del bucle.
        while not env.unwrapped.done:
            if pygame.event.get(pygame.QUIT):
                break

            # Leemos las flechas que estamos pulsando y las convertimos en acción (0-8).
            accion = leer_accion()
            # Aplicamos la acción y guardamos resultados.
            _, recompensa, terminado, truncado, info = env.step(accion)
            # Sumamos la recompensa de ese paso.
            retorno += recompensa
            # Salimos del bucle si se ha cerrado la ventana con la X.
            if env.unwrapped.done:
                break

            # Si el intento ha acabado, imprimimos el retorno total y si hemos aparcado.
            if terminado or truncado:
                exito = "sí" if info["is_success"] else "no"
                print(f"Fin del intento | retorno = {retorno:.2f} | aparcado = {exito}",
                      flush=True)
                # Reseteamos
                env.reset()
                retorno = 0.0


if __name__ == "__main__":
    main()
