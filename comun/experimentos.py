"""Configuracion y resumen de experimentos con varias semillas."""

import json
from itertools import count
from os.path import lexists, samestat
from pathlib import Path

import numpy as np
import yaml

import comun.graficas as graf


### PREPARACIÓN DE LA EJECUCIÓN ###

def cargar_experimento(script):
    """
    Carga los hiperparámetros y ajustes del YAML.
    Devuelve la carpeta del script y el YAML como un diccionario.
    """
    carpeta = Path(script).resolve().parent
    ruta = carpeta / "config" / "general_parameters.yaml"
    return carpeta, yaml.safe_load(ruta.read_text(encoding="utf-8"))


def semillas_entrenamiento(config):
    """
    Comprueba que las semillas de entrenamiento sean enteros distintos.
    Devuelve la lista de semillas.
    """
    semillas = config["entrenamiento"]["semillas"]
    if (not semillas or any(type(s) is not int or not 0 <= s < 2**32 for s in semillas)
            or len(set(semillas)) != len(semillas)):
        raise ValueError("Indica semillas de entrenamiento distintas entre 0 y 4294967295.")
    return semillas


def escenarios(config):
    """
    Comprueba que la semilla inicial sea como mínimo 0 y que haya al menos un episodio.
    Devuelve el rango de semillas.
    """
    inicio, cantidad = config["semilla_inicial"], config["episodios"]
    if inicio < 0 or cantidad < 1:
        raise ValueError("Indica una semilla inicial no negativa y al menos un episodio.")
    return range(inicio, inicio + cantidad)


def preparar_salida(salida):
    """Crea la carpeta de salida o la respalda si ya existe."""
    try:
        salida.mkdir(parents=True, exist_ok=False)
        return
    except FileExistsError:
        pass

    # En el caso de que no se cree la carpeta (ruta no válida o ya existe):
    if salida.is_symlink() or not salida.is_dir():
        raise SystemExit(f"La ruta de salida no es válida: {salida.absolute()}")
    anterior = salida.stat()
    print(f"La carpeta de salida ya existe: {salida.absolute()}", flush=True)
    try:
        respuesta = input("[Enter/C] Cancelar | [R] Reutilizar ese nombre: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        respuesta = ""
    if respuesta not in {"r", "reutilizar"}:
        raise SystemExit("Entrenamiento cancelado. Se conserva la carpeta anterior.")

    for numero in count(1):
        respaldo = salida.with_name(f"{salida.name}_respaldo_{numero:02d}")
        if not lexists(respaldo):
            break

    if not salida.exists() or not samestat(salida.stat(), anterior):
        raise SystemExit("La carpeta de salida ha cambiado. Vuelve a ejecutar el entrenamiento.")

    # Si ya existe y se desea reutilizar, se renombra la carpeta anterior y se crea una nueva.
    salida.rename(respaldo)
    print(f"Respaldo guardado | {respaldo.absolute()}", flush=True)
    salida.mkdir(exist_ok=False)


### ELECCIÓN DEL MEJOR MODELO ###

def puntuacion_validacion(resultado):
    """
    Devuelve una puntuación para comparar modelos.
    Prioridad: más aparcamientos, menos choques, mayor retorno medio.
    """
    return resultado["exitos"], -resultado["choques"], resultado["retorno_medio"]


### PREPARACIÓN Y MUESTRA DE RESULTADOS DE TEST ###

def validar_seleccion(seleccion):
    """Comprueba las opciones de visualización y convierte una semilla individual en una lista."""
    # Una sola semilla se trata como una lista de escenarios de un elemento.
    if type(seleccion) is int:
        seleccion = [seleccion]
    # Admitimos un booleano, el modo en_directo o una lista de semillas no negativas.
    if type(seleccion) is not bool and seleccion != "en_directo" and (
        not isinstance(seleccion, list)
        or any(type(semilla) is not int or semilla < 0 for semilla in seleccion)
    ):
        raise ValueError("ver_episodios admite false, true, en_directo, una semilla o una lista de semillas no negativas.")
    return seleccion


def reproducir_resultados(seleccion, modelos, reproducir):
    """
    Muestra los resultados de los episodios según lo indicado.

    seleccion: False por defecto (no muestra nada). También puede ser True (muestra el primer aparcamiento exitoso)
    o una lista de semillas (muestra esos intentos en concreto).
    Cuando es "en_directo" (muestra conforme se ejecutan), esta función no hace nada.
    modelos: resultados de cada modelo, con sus intentos y si logró aparcar.
    reproducir: función que vuelve a ejecutar un intento para mostrarlo.
    Recibe la posición del modelo en la lista y la semilla del escenario.
    """
    if seleccion is True:
        for indice, modelo in enumerate(modelos):
            for episodio in modelo["episodios"]:
                if episodio["exito"]:
                    reproducir(indice, episodio["semilla"], aparco=True)
                    return
        print("Ningún modelo aparcó correctamente en esta evaluación.", flush=True)
    elif isinstance(seleccion, list):
        for semilla in seleccion:
            reproducir(0, semilla)


class VistaEvaluacion:
    """
    Muestra el simulador durante el test y permite cerrar la ventana y que la prueba continue.
    Se utiliza cuando se marca seleccion="en_directo" en la evaluación de test.
    """

    def __init__(self, activa):
        self.activa = activa
        self.reloj = None

    def mostrar(self, env):
        if not self.activa:
            return
        import pygame

        if pygame.display.get_init() and pygame.event.get(pygame.QUIT):
            self.activa = False
            pygame.display.quit()
            print("Ventana cerrada. La evaluación continúa sin imagen.", flush=True)
            return
        imagen = env.render()
        env.unwrapped.enable_auto_render = False
        pantalla = pygame.display.get_surface()
        if pantalla is None:
            pantalla = pygame.display.set_mode((imagen.shape[1], imagen.shape[0]))
            self.reloj = pygame.time.Clock()
        pantalla.blit(pygame.surfarray.make_surface(imagen.swapaxes(0, 1)), (0, 0))
        pygame.display.flip()
        self.reloj.tick(env.unwrapped.config["policy_frequency"])


### GUARDADO DE RESULTADOS DE TEST ###

def guardar_evaluacion(ruta, nombre, semillas, aleatorio, modelos, *, resumen_terminal=False, metadatos=None):
    """
    Guarda los resultados de la evaluación en un archivo JSON.
    Recibe la ruta de salida, el nombre del algoritmo, los escenarios de la prueba,
    los resultados del agente aleatorio y los de cada modelo entrenado.

    resumen_terminal: False por defecto. True para mostrar un resumen más detallado en la terminal.
    metadatos: diccionario opcional con información adicional que se guardará en el JSON.
    """
    if resumen_terminal and (ruta.suffix.lower() != ".json"
                             or ruta.name.lower() in {"entrenamiento.json", "resumen.json"}):
        raise ValueError("Indica un informe de evaluación .json distinto del resumen de entrenamiento.")

    series = {"Aleatorio": [ep["retorno"] for ep in aleatorio["episodios"]]}

    if resumen_terminal:
        print(f"{nombre} | {len(semillas)} escenarios de evaluación ({semillas[0]}–{semillas[-1]})")
        n = len(aleatorio["episodios"])
        print(f"Aleatorio | aparcamientos {aleatorio['exitos']}/{n} "
              f"({aleatorio['exitos'] / n:.1%}) | choques {aleatorio['choques']} "
              f"| retorno medio {aleatorio['retorno_medio']:.2f}", flush=True)

    # Calculamos las tasas de aparcamiento y choque, y agrupamos los retornos para la gráfica.
    for modelo in modelos:
        episodios = modelo["episodios"]
        modelo["tasa_exito"] = modelo["exitos"] / len(episodios)
        modelo["tasa_choques"] = modelo["choques"] / len(episodios)
        etiqueta = f"Semilla {modelo['semilla']}" if modelo["semilla"] is not None else nombre
        series[etiqueta] = [ep["retorno"] for ep in episodios]

        if resumen_terminal:
            print(f"{etiqueta} | aparcamientos {modelo['exitos']}/{len(episodios)} "
                  f"({modelo['tasa_exito']:.1%}) | choques {modelo['choques']} "
                  f"| retorno medio {modelo['retorno_medio']:.2f}", flush=True)
        else:
            print(f"{etiqueta} | aparcamientos {modelo['exitos']}/{len(episodios)} "
                  f"| choques {modelo['choques']} | retorno {modelo['retorno_medio']:.2f}", flush=True)

    # Calculamos los promedios y desviaciones típicas de las métricas de todos los modelos.
    promedios = {}
    for metrica in ("retorno_medio", "tasa_exito", "tasa_choques"):
        valores = [modelo[metrica] for modelo in modelos]
        promedios[metrica] = {
            "media": float(np.mean(valores)),
            "desviacion_tipica": float(np.std(valores, ddof=1)) if len(valores) > 1 else None,
        }
    informe = {
        "algoritmo": nombre, "semillas_evaluacion": list(semillas),
        "aleatorio": aleatorio, "modelos": modelos, "promedios": promedios,
    }
    if metadatos:
        informe.update(metadatos)

    # Elegimos el modelo con los datos de validación y añadimos al informe su resultado del test.
    elegido = None
    if resumen_terminal and all(modelo.get("validacion_mejor") is not None for modelo in modelos):
        elegido = max(modelos, key=lambda modelo: puntuacion_validacion(modelo["validacion_mejor"]))
        informe["modelo_elegido"] = elegido
    ruta.write_text(json.dumps(informe, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    graf.guardar_grafica_test(ruta.with_suffix(".png"), nombre, semillas, series)

    if resumen_terminal:
        exitos = sum(modelo["exitos"] for modelo in modelos)
        total = sum(len(modelo["episodios"]) for modelo in modelos)
        print(f"Promedio {nombre} ({len(modelos)} modelos) | aparcamientos {exitos}/{total} "
              f"({promedios['tasa_exito']['media']:.1%}) "
              f"| retorno medio {promedios['retorno_medio']['media']:.2f}")
        if elegido is not None:
            print(f"Modelo elegido en validación | semilla {elegido['semilla']} "
                  f"| resultado en test {elegido['exitos']}/{len(elegido['episodios'])} "
                  f"({elegido['tasa_exito']:.1%})")
        print(f"Resultados guardados en {ruta.name} y {ruta.with_suffix('.png').name}", flush=True)
    return informe
