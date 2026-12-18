"""Genera la tabla del test y la gráfica de aprendizaje de DQN, PPO y SAC."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import algoritmo1.dqn.algoritmo as dqn_algoritmo
import algoritmo2.ppo_test as ppo_test
import comun.experimentos as exp
import comun.graficas as graf


CARPETAS = {"dqn": "algoritmo1", "ppo": "algoritmo2", "sac": "algoritmo3"}


def leer_json(ruta):
    try:
        return json.loads(ruta.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise SystemExit(f"Falta {ruta}. Revisa la salida del YAML y si el entrenamiento y el test han terminado.") from None


def cargar_resultados(raiz, metodo):
    """Busca los JSON de la ejecución que indica el YAML del método."""
    carpeta, config = exp.cargar_experimento(raiz / CARPETAS[metodo] / f"{metodo}_train.py")
    salida = carpeta / config["entrenamiento"]["salida"]
    ruta_entrenamiento = salida / "entrenamiento.json"
    if metodo == "dqn" and not ruta_entrenamiento.is_file():
        respaldo = salida / f"c{config['dqn']['frecuencia_red_objetivo']}" / "resumen.json"
        if respaldo.is_file():
            ruta_entrenamiento = respaldo
            salida = respaldo.parent

    entrenamiento = leer_json(ruta_entrenamiento)
    aprendizaje = leer_json(salida / f"aprendizaje_{metodo}.json")
    evaluacion = leer_json(salida / "evaluacion.json")

    modelos = entrenamiento["entrenamientos"]
    entrenados = {(modelo["semilla"], modelo["modelo"]) for modelo in modelos}
    evaluados = {(modelo["semilla"], modelo["modelo"]) for modelo in evaluacion["modelos"]}
    if not entrenados or entrenados != evaluados:
        raise SystemExit(f"Los modelos de evaluacion.json no coinciden con el entrenamiento de {salida}.")

    segundos = 0
    for modelo in modelos:
        if "segundos" in modelo:
            segundos += modelo["segundos"]
        else:
            # SAC guarda el tiempo dentro del informe de cada semilla.
            informe = (salida / modelo["modelo"]).with_name("entrenamiento.json")
            segundos += leer_json(informe)["segundos"]
    print(f"{metodo.upper()} | {salida}", flush=True)
    return entrenamiento, aprendizaje, evaluacion, segundos


def curva_media(curvas):
    """Promedia los retornos de las semillas en cada paso de validación."""
    historiales = list(curvas.values())
    pasos = [punto["paso"] for punto in historiales[0]] if historiales else []
    if not pasos or any([punto["paso"] for punto in historial] != pasos for historial in historiales):
        raise SystemExit("Las semillas de cada método deben tener los mismos puntos de validación.")
    retornos = [mean(punto["retorno_medio"] for punto in grupo) for grupo in zip(*historiales)]
    return pasos, retornos, len(historiales)


def fila_test(nombre, modelos, *, segundos=None, umbral=None, paso_umbral=None):
    episodios = [episodio for modelo in modelos for episodio in modelo["episodios"]]
    retornos = [episodio["retorno"] for episodio in episodios]
    medias = [modelo["retorno_medio"] for modelo in modelos]
    exitos = sum(episodio["exito"] for episodio in episodios)
    choques = sum(episodio["choque"] for episodio in episodios)
    return {
        "metodo": nombre,
        "modelos_entrenados": len(modelos) if segundos is not None else 0,
        "episodios_test": len(episodios),
        "aparcamientos": exitos,
        "exito_pct": round(100 * exitos / len(episodios), 2),
        "choques": choques,
        "choques_pct": round(100 * choques / len(episodios), 2),
        "retorno_medio": round(mean(retornos), 4),
        "desviacion_retorno_por_episodio": round(stdev(retornos), 4) if len(retornos) > 1 else None,
        "desviacion_retorno_entre_semillas": round(stdev(medias), 4) if len(medias) > 1 else None,
        "tiempo_entrenamiento_segundos": round(segundos, 2) if segundos is not None else None,
        "umbral_retorno_validacion": umbral,
        "pasos_hasta_umbral": paso_umbral,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--umbral-retorno", type=float,
                        help="Retorno medio de validación que se quiere alcanzar.")
    umbral = parser.parse_args().umbral_retorno
    if umbral is not None and not isfinite(umbral):
        parser.error("El umbral de retorno debe ser un número finito.")

    raiz = Path(__file__).resolve().parent
    datos = {metodo: cargar_resultados(raiz, metodo) for metodo in CARPETAS}
    dqn, aprendizaje_dqn, test_dqn, _ = datos["dqn"]
    protocolo = dqn["configuracion"]["entrenamiento"]
    semillas_validacion = aprendizaje_dqn["semillas_validacion"]
    semillas_test = test_dqn["semillas_evaluacion"]
    curvas = {}
    filas = []

    for metodo, (entrenamiento, aprendizaje, test, segundos) in datos.items():
        ajustes = entrenamiento["configuracion"]["entrenamiento"]
        if (ajustes["semillas"] != protocolo["semillas"] or ajustes["pasos"] != protocolo["pasos"]
                or aprendizaje["semillas_validacion"] != semillas_validacion
                or test["semillas_evaluacion"] != semillas_test):
            raise SystemExit(f"{metodo.upper()} tiene otras semillas, escenarios o presupuesto de pasos.")

        pasos, retornos, cantidad = curva_media(aprendizaje["curvas"])
        if pasos[-1] != protocolo["pasos"] or cantidad != len(ajustes["semillas"]):
            raise SystemExit(f"El historial de aprendizaje de {metodo.upper()} está incompleto.")
        nombre = test["algoritmo"]
        curvas[nombre] = pasos, retornos, cantidad
        paso_umbral = None
        if umbral is not None:
            paso_umbral = next((paso for paso, retorno in zip(pasos, retornos) if retorno >= umbral), None)
        filas.append(fila_test(nombre, test["modelos"], segundos=segundos, umbral=umbral, paso_umbral=paso_umbral))

    # La tabla usa los resultados aleatorios ya guardados en el test.
    filas.append(fila_test("Aleatorio discreto", [test_dqn["aleatorio"]]))
    aleatorio_ppo = datos["ppo"][2]["aleatorio"]
    aleatorio_sac = datos["sac"][2]["aleatorio"]
    if aleatorio_ppo["episodios"] == aleatorio_sac["episodios"]:
        filas.append(fila_test("Aleatorio continuo", [aleatorio_ppo]))
    else:
        filas.append(fila_test("Aleatorio continuo (PPO)", [aleatorio_ppo]))
        filas.append(fila_test("Aleatorio continuo (SAC)", [aleatorio_sac]))

    # Las líneas de referencia de la gráfica se miden en los escenarios de validación.
    penalizacion = dqn["configuracion"]["test"]["penalizacion_choque"]
    retorno_discreto = mean(retorno for retorno, _ in dqn_algoritmo.evaluar(
        dqn_algoritmo.politica_aleatoria, semillas_validacion, penalizacion_choque=penalizacion,
    ))
    retorno_continuo = ppo_test.evaluar_modelo(None, semillas_validacion)["retorno_medio"]

    salida = raiz / "resultados" / f"comparacion_{protocolo['pasos']}"
    salida.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=salida) as temporal:
        temporal = Path(temporal)
        tabla = temporal / "tabla_test.csv"
        grafica = temporal / "aprendizaje_comparado.png"
        with tabla.open("w", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
            escritor.writeheader()
            escritor.writerows(filas)
        graf.guardar_aprendizaje_comparado(grafica, curvas, semillas_validacion, retorno_discreto, retorno_continuo)
        for archivo in (tabla, grafica):
            destino = archivo.replace(salida / archivo.name)
            print(f"Guardado | {destino}")


if __name__ == "__main__":
    main()
