"""Guarda las curvas de validación durante el entrenamiento y del test final."""

import json
import re

import numpy as np


# Paleta Okabe-Ito (para personas con daltonismo).
COLORES_SEMILLA = {7: "#0072B2", 17: "#D55E00", 27: "#009E73"}


def color_semilla(nombre):
    """Devuelve un color para la curva de la semilla indicada en el nombre."""
    coincidencia = re.search(r"(?:^Semilla |(?:^|_)semilla_?)(\d+)", nombre)
    return COLORES_SEMILLA.get(int(coincidencia[1])) if coincidencia else None


def registrar_validacion(historial, paso, resultados):
    """Añade un punto de validación al historial."""
    retornos, exitos = zip(*resultados)
    punto = {
        "paso": paso,
        "retorno_medio": float(np.mean(retornos)),
        "exitos": int(sum(exitos)),
        "episodios": len(exitos),
    }
    historial.append(punto)
    return punto


def guardar_aprendizaje(ruta, algoritmo, curvas, semillas, *, conjunta=False):
    """Crea dos gráficas, una encima de la otra. Arriba va el retorno medio y abajo el número de aparcamientos."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(9, 6), layout="constrained")
    retorno, exitos = fig.subplots(2, 1, sharex=True)
    estilo = "-" if conjunta else "o-"
    for nombre, historial in curvas.items():
        pasos = [punto["paso"] for punto in historial]
        linea, = retorno.plot(
            pasos, [punto["retorno_medio"] for punto in historial],
            estilo, color=color_semilla(nombre), label=nombre,
        )
        exitos.plot(pasos, [punto["exitos"] for punto in historial], estilo, color=linea.get_color())

    fig.suptitle(f"{algoritmo} · Aprendizaje en {len(semillas)} escenarios fijos")
    retorno.set_ylabel("Retorno medio")
    retorno.legend()
    exitos.set(xlabel="Pasos de entrenamiento", ylabel="Aparcamientos",
               ylim=(-0.25, len(semillas) + 0.25))
    exitos.yaxis.set_major_locator(MaxNLocator(integer=True))
    for eje in (retorno, exitos):
        eje.grid(alpha=0.25)
    fig.savefig(ruta.with_suffix(".png"), dpi=150)
    datos = {"semillas_validacion": list(semillas), "curvas": curvas}
    ruta.with_suffix(".json").write_text(json.dumps(datos, indent=2) + "\n", encoding="utf-8")
    etiqueta = "Gráfica conjunta guardada" if conjunta else "Gráfica guardada"
    print(f"{etiqueta} | {ruta.with_suffix('.png')}")


def guardar_grafica_test(ruta, algoritmo, semillas, series):
    """
    Crea una gráfica con el retorno de cada escenario de los test. Dibuja en gris al agente aleatorio y
    usa los colores de las semillas para los modelos entrenados.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(9, 4), layout="constrained")
    eje = fig.subplots()
    for nombre, retornos in series.items():
        color = "0.45" if nombre == "Aleatorio" else color_semilla(nombre)
        eje.plot(semillas, retornos, "o-", color=color, label=nombre)
    eje.set(title=f"{algoritmo} · Test final", xlabel="Semilla del escenario",
            ylabel="Retorno del episodio")
    eje.xaxis.set_major_locator(MaxNLocator(integer=True))
    eje.grid(alpha=0.25)
    eje.legend()
    fig.savefig(ruta, dpi=150)
    print(f"Gráfica del test guardada en {ruta}")


def guardar_aprendizaje_comparado(ruta, curvas, semillas, retorno_discreto, retorno_continuo):
    """Dibuja el retorno medio por método y las referencias aleatorias."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(9, 5), layout="constrained")
    eje = fig.subplots()
    eje.set_prop_cycle(color=list(COLORES_SEMILLA.values()))
    for nombre, (pasos, retornos, cantidad) in curvas.items():
        eje.plot(pasos, retornos, label=f"{nombre} ({cantidad} semillas)")
    eje.axhline(retorno_discreto, color="0.35", linestyle="--", label="Aleatorio discreto")
    eje.axhline(retorno_continuo, color="0.35", linestyle=":", label="Aleatorio continuo")
    eje.set(title=f"Aprendizaje en {len(semillas)} escenarios de validación",
            xlabel="Pasos de entrenamiento", ylabel="Retorno medio por episodio")
    eje.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    eje.grid(axis="y", alpha=0.25)
    eje.legend(loc="lower right")
    fig.savefig(ruta, dpi=150)
