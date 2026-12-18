"""Permite aparcar con las nueve acciones discretas usando las flechas del teclado."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demostraciones.simulacion as simulacion
import pygame


def leer_accion(_anterior=None):
    """Convierte las flechas pulsadas en una de las nueve acciones."""
    teclas = pygame.key.get_pressed()
    aceleracion = int(teclas[pygame.K_UP]) - int(teclas[pygame.K_DOWN])
    giro = int(teclas[pygame.K_RIGHT]) - int(teclas[pygame.K_LEFT])

    # Cada grupo de aceleración tiene tres giros posibles.
    #
    # Aceleración    Giro -1    Giro 0    Giro +1
    #     -1            0          1         2
    #      0            3          4         5
    #     +1            6          7         8
    return 3 * (aceleracion + 1) + (giro + 1)


def main():
    """Abre el entorno discreto para conducir con el teclado."""
    simulacion.mostrar_manual("discretos", leer_accion, 4)


if __name__ == "__main__":
    main()
