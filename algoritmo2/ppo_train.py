"""Entrena PPO con acciones continuas y guarda el modelo."""

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import algoritmo2.ppo.algoritmo as algoritmo
import algoritmo2.ppo.curriculo as curriculo
import comun.experimentos as exp
import comun.graficas as graf
import comun.terminal_entrenamiento as terminal


def main():
    """Carga el YAML y prepara el entrenamiento de PPO."""
    carpeta, config = exp.cargar_experimento(__file__)
    entrenamiento = config["entrenamiento"]
    # Preparamos las semillas de entrenamiento y los escenarios fijos de validación.
    semillas = exp.semillas_entrenamiento(config)
    validacion = exp.escenarios(config["validacion"])
    validar_cada = config["validacion"]["cada_pasos"]
    if type(validar_cada) is not int or validar_cada < 1:
        raise ValueError("El intervalo de validación debe ser un entero positivo.")
    validar_configuracion(entrenamiento, config["ppo"])
    salida = carpeta / entrenamiento["salida"]
    exp.preparar_salida(salida)
    ejecutar(config, semillas, validacion, validar_cada, salida)


def ejecutar(config, semillas, validacion, validar_cada, salida):
    """Entrena una red por semilla y guarda los resultados conjuntos."""
    entrenamiento = config["entrenamiento"]
    parametros = config["ppo"]
    inicio = perf_counter()
    nombre = "PPO"
    ancho = parametros["ancho"]
    red = f"{ancho}×{ancho}"
    observacion = "relativa" if parametros["relativo"] or parametros["curriculo"] else "original"
    recompensa = "currículo" if parametros["curriculo"] else "por progreso" if parametros["recompensa_progreso"] else "original"
    terminal.mostrar_inicio(nombre, semillas, entrenamiento["pasos"],
                   f"gamma {parametros['gamma']:g} | red {red} | observación {observacion} "
                   f"| recompensa {recompensa} | bonus +{parametros['bonus']:g}")
    resultados = []
    curvas = {}
    # Cada semilla empieza un entrenamiento independiente con sus propios pesos iniciales.
    for indice, semilla in enumerate(semillas, 1):
        progreso = terminal.Progreso(semilla, indice, len(semillas), entrenamiento["pasos"])
        resultado, curva = entrenar_semilla(config, semilla, salida, validacion, validar_cada, progreso)
        resultados.append({"semilla": semilla, **resultado, "segundos": progreso.segundos()})
        curvas.update(curva)
    (salida / "entrenamiento.json").write_text(
        json.dumps({"configuracion": config, "entrenamientos": resultados}, indent=2) + "\n",
        encoding="utf-8",
    )
    terminal.mostrar_fin(nombre, len(semillas), inicio)
    graf.guardar_aprendizaje(salida / "aprendizaje_ppo", nombre, curvas, validacion, conjunta=True)


def validar_configuracion(entrenamiento, parametros):
    """Comprueba los ajustes del YAML antes de empezar a entrenar."""
    # La variante de giro también es un tipo de currículo.
    parametros["curriculo"] = parametros["curriculo"] or parametros["curriculo_giro"]
    if type(entrenamiento["pasos"]) is not int or entrenamiento["pasos"] < 2:
        raise ValueError("Usa al menos dos pasos.")
    gamma = parametros["gamma"]
    if gamma is None or not 0 <= gamma <= 1:
        raise ValueError("Gamma debe estar entre 0 y 1.")
    if entrenamiento["duracion"] < 1:
        raise ValueError("La duración debe ser positiva.")
    bonus = parametros["bonus"]
    if bonus is None or not math.isfinite(bonus) or bonus < 0:
        raise ValueError("El bonus debe ser finito y no negativo.")
    if type(parametros["ancho"]) is not int or parametros["ancho"] < 1:
        raise ValueError("El ancho de la red debe ser un entero positivo.")
    # El currículo calcula su propia recompensa y es donde se usa el peso adicional de orientación.
    if parametros["curriculo"] and parametros["recompensa_progreso"]:
        raise ValueError("El currículo utiliza su propia recompensa de entrenamiento.")
    peso = parametros["peso_orientacion"]
    if not math.isfinite(peso) or peso < 0:
        raise ValueError("El peso de orientación debe ser finito y no negativo.")
    if peso and not parametros["curriculo"]:
        raise ValueError("Usa peso_orientacion con curriculo o curriculo_giro.")
    kl = parametros["kl_objetivo"]
    if kl is not None and (not math.isfinite(kl) or kl <= 0):
        raise ValueError("El objetivo KL debe ser finito y positivo.")



def entrenar_semilla(config, semilla, directorio, semillas_validacion, validar_cada, progreso):
    """Entrena una red desde cero y guarda el mejor modelo y el modelo final."""
    entrenamiento = config["entrenamiento"]
    parametros = config["ppo"]
    torch.set_num_threads(1)
    # Fijamos la semilla de PyTorch para los pesos iniciales y las acciones que muestrea el actor.
    torch.manual_seed(semilla)
    # Al usar currículo, la red siempre recibe la observación relativa a la plaza.
    modelo = algoritmo.ActorCritico(parametros["ancho"], relativo=parametros["curriculo"] or parametros["relativo"])
    historial = []
    salida = directorio / f"semilla_{semilla}"
    salida.mkdir()
    ruta_mejor = salida / "modelo_mejor.pt"
    mejor = None

    def validar(paso, modelo):
        """Prueba el modelo en los escenarios de validación y guarda las métricas."""
        nonlocal mejor
        # Validamos en otro entorno para que la evaluación no interrumpa el entrenamiento.
        with algoritmo.crear_entorno() as env:
            # Para la variante de giro, usamos siempre el nivel de mayor dificultad.
            validacion = curriculo.AparcamientoGradual(env, giros=(curriculo.GIROS_CURRICULO[-1],)) if parametros["curriculo_giro"] else env
            resultados = algoritmo.evaluar(validacion, modelo, semillas_validacion)
        episodios = resultados["episodios"]
        punto = graf.registrar_validacion(historial, paso, [(ep["retorno"], ep["exito"]) for ep in episodios])
        punto["choques"] = resultados["choques"]
        progreso.validar(punto, len(episodios))
        # Excluimos el paso cero y elegimos por más aparcamientos, menos choques y mayor retorno.
        if paso > 0 and (mejor is None or exp.puntuacion_validacion(punto) > exp.puntuacion_validacion(mejor)):
            # Primero escribimos el modelo completo en un archivo temporal y después sustituimos el mejor guardado.
            with TemporaryDirectory(dir=salida) as carpeta:
                temporal = Path(carpeta) / ruta_mejor.name
                torch.save(modelo.state_dict(), temporal)
                temporal.replace(ruta_mejor)
            mejor = punto


    # Entrenamos con la duración indicada en el YAML y activamos el currículo si se ha pedido.
    with algoritmo.crear_entorno(duracion=entrenamiento["duracion"]) as env:
        entorno = curriculo.AparcamientoGradual(
            env, giros=curriculo.GIROS_CURRICULO if parametros["curriculo_giro"] else None,
            peso_orientacion=parametros["peso_orientacion"],
        ) if parametros["curriculo"] else env
        algoritmo.entrenar(
            entorno,
            modelo, entrenamiento["pasos"], semilla, gamma=parametros["gamma"],
            recompensa_progreso=parametros["recompensa_progreso"], al_validar=validar,
            # El currículo activa la normalización de ventajas durante el entrenamiento.
            normalizar_ventajas=parametros["curriculo"] or parametros["normalizar_ventajas"],
            bonus=parametros["bonus"],
            kl_objetivo=parametros["kl_objetivo"], validar_cada=validar_cada,
            al_progresar=progreso.actualizar,
        )

    # Guardamos también el modelo del último paso, aunque el mejor pueda haberse obtenido antes.
    ruta = salida / "modelo_final.pt"
    torch.save(modelo.state_dict(), ruta)
    progreso.terminar()
    print(f"Mejor modelo guardado | paso {mejor['paso']} | {ruta_mejor}")
    print(f"Modelo final guardado | {ruta}")
    for punto in historial:
        punto["seleccionado"] = punto is mejor
    ancho = modelo.actor[0].out_features
    profundidad = sum(isinstance(capa, torch.nn.Linear) for capa in modelo.actor) - 1
    nombre_curva = f"Semilla {semilla} · red {'×'.join([str(ancho)] * profundidad)} · γ = {parametros['gamma']:g}"
    if parametros["curriculo_giro"] or parametros["peso_orientacion"]:
        nombre_curva += f" · peso adicional de orientación = {parametros['peso_orientacion']:g}"
    curva = {nombre_curva: historial}
    graf.guardar_aprendizaje(
        directorio / f"aprendizaje_ppo_semilla{semilla}", "PPO",
        curva, semillas_validacion,
    )
    return {"modelo": ruta_mejor.relative_to(directorio).as_posix(),
            "modelo_final": ruta.relative_to(directorio).as_posix(),
            "validacion_mejor": mejor}, curva


if __name__ == "__main__":
    main()
