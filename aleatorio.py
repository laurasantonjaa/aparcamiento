"""Demostracion del aparcamiento con nueve acciones discretas, sin entrenar.
Ejecutar con el Python de .venv. Cerrar la ventana para salir.
"""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--captura', action='store_true', help='Comprueba pasos y guarda una imagen sin ventana')
    args = parser.parse_args()
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
    from entorno import crear_entorno

    # Abrimos el entorno de aparcamiento (parking-v0).
    env = crear_entorno(
        render_mode='rgb_array' if args.captura else 'human',
        offscreen_rendering=args.captura,
    )

    # Iniciamos el primer intento. obs guarda los datos iniciales del coche y de la plaza.
    # El coche empieza en (0, 0). La semilla fija su orientación y la plaza que le toca.
    obs, info = env.reset(seed=7)
    print('Acciones:', env.action_space, flush=True)
    print('Niveles normalizados: aceleracion [-1, 0, 1], direccion [-1, 0, 1].', flush=True)
    print('Es una demostracion de acciones aleatorias; NO es un agente entrenado.', flush=True)

    # Fijamos la semilla para poder repetir la misma secuencia de acciones aleatorias del primer intento.
    env.action_space.seed(7)

    try:
        if args.captura:
            env.step(4)  # Primer paso con aceleración y giro a cero, antes de la captura.
            frame = env.render()
            from PIL import Image
            output = Path(__file__).resolve().parent / 'resultados' / 'entorno_discreto.png'
            output.parent.mkdir(exist_ok=True)
            Image.fromarray(frame).save(output)

            for _ in range(100):
                # Elegimos una de las nueve acciones al azar.
                action = env.action_space.sample()
                # Comprobamos que la acción pertenece al espacio de acciones.
                assert env.action_space.contains(action)
                # step aplica la acción y devuelve la nueva observación, la recompensa,
                # si termina o trunca, y datos extra.
                obs, reward, term, trunc, info = env.step(action)
                # Comprobamos que la observación tiene el formato esperado.
                assert env.observation_space.contains(obs)
                # Empezamos otro intento si el coche aparca o choca (term)
                # o si se agota el tiempo (trunc).
                if term or trunc:
                    env.reset()
            print('100 pasos comprobados. Imagen:', output, flush=True)

        else:
            print('La ventana se cerrara tras 100 decisiones o al pulsar su X.', flush=True)
            for _ in range(100):
                # Salimos del bucle si se ha cerrado la ventana con la X.
                if env.unwrapped.done:
                    break
                # Elegimos una acción al azar y la aplicamos al coche (como antes arriba).
                obs, reward, term, trunc, info = env.step(env.action_space.sample())
                # Si el intento ha acabd, reseteamos.
                if term or trunc:
                    env.reset()

    # Ctrl+C detiene la demostración.
    except KeyboardInterrupt:
        pass

    # Cerramos el simulador al salir, incluso si se interrumpe la demostración.
    finally:
        env.close()


if __name__ == '__main__':
    main()
