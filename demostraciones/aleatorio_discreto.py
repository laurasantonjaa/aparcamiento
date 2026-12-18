"""Muestra el comportamiento del coche con acciones discretas al azar."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demostraciones.simulacion as simulacion


CAPTURA = False  # True para comprobar los pasos sin ventana y guardar una imagen.


def main():
    """Abre el entorno discreto y prueba sus nueve acciones al azar."""
    ruta_captura = None
    if CAPTURA:
        ruta_captura = Path(__file__).resolve().parents[1] / "resultados" / "entorno_discreto.png"

    # La acción 4 corresponde a aceleración y dirección iguales a cero.
    simulacion.mostrar_aleatorio("discretos", 4, ruta_captura)


if __name__ == "__main__":
    main()
