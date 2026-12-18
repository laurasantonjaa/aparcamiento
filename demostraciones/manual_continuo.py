"""Permite aparcar con mandos continuos usando las flechas del teclado."""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demostraciones.simulacion as simulacion
import pygame


CAMBIO = 0.2  # Cuánto puede cambiar cada mando por decisión.


def leer_accion(anterior):
    """Calcula una aceleración y una dirección que cambian poco a poco entre -1 y 1."""
    teclas = pygame.key.get_pressed()
    aceleracion = int(teclas[pygame.K_UP]) - int(teclas[pygame.K_DOWN])
    giro = int(teclas[pygame.K_RIGHT]) - int(teclas[pygame.K_LEFT])
    objetivo = np.array([aceleracion, giro], dtype=np.float32)

    # Acercamos cada mando al valor de las teclas con pasos pequeños.
    # Al soltar una flecha, el mando vuelve progresivamente a cero.
    cambio = np.clip(objetivo - anterior, -CAMBIO, CAMBIO)
    return anterior + cambio


def main():
    """Abre el entorno continuo para conducir con el teclado."""
    simulacion.mostrar_manual("continuos", leer_accion, np.zeros(2, dtype=np.float32))


if __name__ == "__main__":
    main()
