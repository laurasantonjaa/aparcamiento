"""Muestra el comportamiento del coche con acciones continuas al azar."""

import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demostraciones.simulacion as simulacion


CAPTURA = False  # True para comprobar los pasos sin ventana y guardar una imagen.


def main():
    """Abre el entorno continuo y prueba valores aleatorios de aceleración y dirección."""
    ruta_captura = None
    if CAPTURA:
        ruta_captura = Path(__file__).resolve().parents[1] / "resultados" / "entorno_continuo.png"

    # La acción neutra tiene los dos mandos a cero, en el formato que espera el simulador.
    accion_neutra = np.zeros(2, dtype=np.float32)
    simulacion.mostrar_aleatorio("continuos", accion_neutra, ruta_captura)


if __name__ == "__main__":
    main()
