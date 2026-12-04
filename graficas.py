"""Guarda las curvas de validación durante el entrenamiento y del test final."""

import json

import numpy as np


PASOS_ENTRE_VALIDACIONES = 10_240
SEMILLAS_VALIDACION = tuple(range(2000, 2005))


def registrar_validacion(historial, paso, resultados):
    retornos, exitos = zip(*resultados)
    punto = {
        "paso": paso,
        "retorno_medio": float(np.mean(retornos)),
        "exitos": int(sum(exitos)),
        "episodios": len(exitos),
    }
    historial.append(punto)
    print(
        f"Validación | paso {paso} | retorno medio {punto['retorno_medio']:.2f} | "
        f"éxitos {punto['exitos']}/{punto['episodios']}",
        flush=True,
    )


def guardar_aprendizaje(ruta, algoritmo, curvas):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(9, 6), layout="constrained")
    retorno, exitos = fig.subplots(2, 1, sharex=True)
    for nombre, historial in curvas.items():
        pasos = [punto["paso"] for punto in historial]
        retorno.plot(pasos, [punto["retorno_medio"] for punto in historial], "o-", label=nombre)
        exitos.plot(pasos, [punto["exitos"] for punto in historial], "o-")

    fig.suptitle(f"{algoritmo} · Aprendizaje en {len(SEMILLAS_VALIDACION)} escenarios fijos")
    retorno.set_ylabel("Retorno medio")
    retorno.legend()
    exitos.set(xlabel="Pasos de entrenamiento", ylabel="Aparcamientos",
               ylim=(-0.25, len(SEMILLAS_VALIDACION) + 0.25))
    exitos.yaxis.set_major_locator(MaxNLocator(integer=True))
    for eje in (retorno, exitos):
        eje.grid(alpha=0.25)
    fig.savefig(ruta.with_suffix(".png"), dpi=150)
    datos = {"semillas_validacion": SEMILLAS_VALIDACION, "curvas": curvas}
    ruta.with_suffix(".json").write_text(json.dumps(datos, indent=2) + "\n", encoding="utf-8")
    print(f"Curva de aprendizaje guardada en {ruta.with_suffix('.png')}")


def guardar_grafica_test(ruta, algoritmo, semillas, series):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(9, 4), layout="constrained")
    eje = fig.subplots()
    for nombre, retornos in series.items():
        eje.plot(semillas, retornos, "o-", label=nombre)
    eje.set(title=f"{algoritmo} · Test final", xlabel="Semilla del escenario",
            ylabel="Retorno del episodio")
    eje.xaxis.set_major_locator(MaxNLocator(integer=True))
    eje.grid(alpha=0.25)
    eje.legend()
    fig.savefig(ruta, dpi=150)
    print(f"Gráfica del test guardada en {ruta}")
