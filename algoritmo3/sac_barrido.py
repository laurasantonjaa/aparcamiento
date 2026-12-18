"""Ejecuta y dibuja el barrido de minilote y gamma de SAC con HER."""

from copy import deepcopy
import json
from pathlib import Path
from shutil import copytree
from statistics import mean, stdev
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comun.experimentos as exp


# Probamos cada configuración durante 40.000 pasos por semilla, con las mismas tres semillas.
PASOS = 40_000
SEMILLAS = (7, 17, 27)
MINILOTES = (64, 96, 128, 192, 256)
GAMMAS = (0.95, 0.97, 0.98, 0.99, 0.995)
FICHERO_HISTORIAL = "entrenamiento.json"
RESULTADOS = Path(__file__).resolve().parent / "resultados"
SALIDA = RESULTADOS / f"barrido_{PASOS}"
BARRIDO_ANTERIOR = RESULTADOS / f"barrido_{PASOS}_anterior"
SOLO_GRAFICAS = False  # True para dibujar con los historiales guardados.

def cargar_configuracion_base():
    """Carga los ajustes de SAC y prepara el presupuesto y los escenarios del barrido."""
    _, config = exp.cargar_experimento(__file__)
    # El barrido usa una duración menor y escenarios propios de validación (3000 a 3009).
    config["entrenamiento"].pop("salida", None)
    config["entrenamiento"].update(pasos=PASOS, semillas=list(SEMILLAS))
    config["validacion"].update(cada_pasos=10_000, semilla_inicial=3000, episodios=10)
    config.pop("test", None)
    return config


def configuracion_prueba(config_base, minilote, gamma):
    """Crea una copia de la configuración con el minilote y gamma que se quieren probar."""
    config = deepcopy(config_base)
    config["sac"].update(batch_size=minilote, gamma=gamma)
    return config


def nombre_prueba(minilote, gamma, gamma_base):
    """Forma el nombre de la prueba a partir del tamaño del minilote y gamma."""
    if gamma == gamma_base:
        return f"minilote_{minilote:03d}"
    return f"gamma_{str(gamma).replace('.', '')}_minilote_{minilote:03d}"


def resumir_prueba(ruta, informe, config, semilla):
    """Comprueba que una ejecución pertenece al barrido y recoge su mejor validación."""
    validacion = config["validacion"]
    presupuesto = config["entrenamiento"]["pasos"]
    # Comprobamos que hay validaciones en el paso cero, en los intervalos previstos y al acabar.
    pasos_esperados = sorted({*range(0, presupuesto, validacion["cada_pasos"]), presupuesto})
    puntos = informe["validaciones"]
    if [punto["paso"] for punto in puntos] != pasos_esperados:
        raise ValueError(f"El historial no cubre los pasos de validación del barrido: {ruta}")
    semillas = list(exp.escenarios(validacion))
    if any([ep["semilla"] for ep in punto["episodios"]] != semillas for punto in puntos):
        raise ValueError(f"El historial usa otros escenarios de validación: {ruta}")

    if informe.get("configuracion") != config or informe.get("semilla") != semilla:
        raise ValueError(f"La configuración guardada es distinta. Usa otra carpeta de barrido: {ruta}")

    # Solo comparamos validaciones posteriores al arranque aleatorio.
    # Elegimos la mejor por más éxitos, menos choques y mayor retorno medio, en ese orden.
    arranque = config["entrenamiento"]["arranque_aleatorio"]
    elegibles = (punto for punto in puntos if punto["paso"] > arranque)
    mejor = max(elegibles, key=exp.puntuacion_validacion)
    # Guardamos la ruta relativa a algoritmo3 para poder consultar el historial en otra máquina.
    historial = ruta.resolve().relative_to(RESULTADOS.parent).as_posix()
    return {
        "semilla": semilla, "historial": historial,
        "segundos": informe["segundos"],
        "validacion_mejor": {
            **{clave: mejor[clave] for clave in (
                "paso", "exitos", "choques", "retorno_medio", "retorno_desviacion",
            )},
            "num_episodios": len(mejor["episodios"]),
        },
    }


def entrenar_prueba(config, semilla, carpeta, indice, total):
    """Entrena una semilla usando la configuración concreta del barrido."""
    import torch

    import algoritmo3.sac_train as train
    import comun.terminal_entrenamiento as terminal

    exp.preparar_salida(carpeta)
    torch.set_num_threads(1)
    progreso = terminal.Progreso(semilla, indice, total, PASOS)
    return train.entrenar_semilla(config, semilla, carpeta, progreso)


def guardar_heatmap(ruta, pruebas, parametro, valores, titulo, etiqueta, fijo, base, limites):
    """Dibuja los resultados de una fase del barrido como un mapa de colores."""
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import PercentFormatter

    datos = {prueba[parametro]: prueba for prueba in pruebas}
    retornos = np.full((1, len(valores)), np.nan)
    tasas = np.full_like(retornos, np.nan)
    tasas_choques = np.full_like(retornos, np.nan)
    etiquetas_retorno = ["—"] * len(valores)
    etiquetas_tasa = ["—"] * len(valores)
    etiquetas_choques = ["—"] * len(valores)

    for columna, valor in enumerate(valores):
        if valor not in datos:
            continue
        prueba = datos[valor]
        validacion = prueba["validacion_mejor"]
        retorno = validacion["retorno_medio"]
        desviacion = validacion["retorno_desviacion"]
        retornos[0, columna] = retorno
        etiquetas_retorno[columna] = f"{retorno:.2f} ± {desviacion:.2f}".replace(".", ",").replace("-", "−")
        for campo, matriz, textos in (
            ("exitos", tasas, etiquetas_tasa),
            ("choques", tasas_choques, etiquetas_choques),
        ):
            porcentaje = 100 * validacion[campo] / validacion["num_episodios"]
            matriz[0, columna] = porcentaje
            textos[columna] = f"{porcentaje:.1f}".removesuffix(".0").replace(".", ",") + " %"

    fig = Figure(figsize=(9, 5.3), layout="constrained")
    ejes = fig.subplots(3, 1, sharex=True)
    pasos = f"{PASOS:,}".replace(",", " ")
    semillas = ", ".join(map(str, SEMILLAS))
    fig.suptitle(f"{titulo} · SAC con HER\n{fijo} · {pasos} pasos por semilla · semillas {semillas}")
    for eje, matriz, textos, nombre, escala, formato in (
        (ejes[0], retornos, etiquetas_retorno, "Retorno medio ± desviación típica entre semillas", limites, None),
        (ejes[1], tasas, etiquetas_tasa, "Tasa media de éxito en validación", (0, 100), PercentFormatter(100)),
        (ejes[2], tasas_choques, etiquetas_choques, "Tasa media de choques en validación", (0, 100), PercentFormatter(100)),
    ):
        imagen = eje.imshow(np.ma.masked_invalid(matriz), cmap="Blues",
                            vmin=escala[0], vmax=escala[1], aspect="auto")
        imagen.cmap.set_bad("#eceff2")
        eje.set_title(nombre, loc="left")
        for columna, (valor, texto) in enumerate(zip(matriz[0], textos)):
            color = "white" if np.isfinite(valor) and imagen.norm(valor) >= 0.7 else "#14212c"
            eje.text(columna, 0, texto, ha="center", va="center",
                     color=color, fontsize=9, fontweight="bold")
        eje.add_patch(Rectangle((valores.index(base) - 0.48, -0.47), 0.96, 0.94,
                                fill=False, lw=1.5, edgecolor="#182432"))
        eje.set_yticks([])
        eje.set_xticks(np.arange(-0.5, len(valores)), minor=True)
        eje.grid(which="minor", color="white", linewidth=1.5)
        eje.tick_params(axis="x", which="both", length=0)
        barra = fig.colorbar(imagen, ax=eje, format=formato)
        if formato is not None:
            barra.set_ticks([0, 25, 50, 75, 100])

    ejes[-1].set_xticks(range(len(valores)), [str(valor).replace(".", ",") for valor in valores])
    ejes[-1].set_xlabel(etiqueta)
    fig.savefig(ruta, dpi=155)


def buscar_historial_anterior(nombre, config, semilla):
    """Busca una prueba anterior de la semilla 17 con la misma configuración y sus modelos."""
    if semilla != 17:
        return None
    for salida in (BARRIDO_ANTERIOR / "gamma_primero", BARRIDO_ANTERIOR):
        carpeta = salida / nombre
        ruta = carpeta / FICHERO_HISTORIAL
        if not ruta.is_file() or not all((carpeta / modelo).is_file()
                                        for modelo in ("modelo_mejor.pt", "modelo_final.pt")):
            continue
        informe = json.loads(ruta.read_text(encoding="utf-8"))
        if informe.get("configuracion") == config and informe.get("semilla") == semilla:
            return carpeta, informe
    return None


def ejecutar_prueba(config_base, salida, minilote, gamma, indice, total):
    """Prueba una combinación de hiperparámetros y resume sus resultados entre semillas."""
    nombre = nombre_prueba(minilote, gamma, config_base["sac"]["gamma"])
    por_semilla = []
    pendientes = []
    for desplazamiento, semilla in enumerate(SEMILLAS):
        config = configuracion_prueba(config_base, minilote, gamma)
        config["entrenamiento"]["semillas"] = [semilla]
        carpeta = salida / nombre / f"semilla_{semilla}"
        ruta = carpeta / FICHERO_HISTORIAL
        numero = (indice - 1) * len(SEMILLAS) + desplazamiento + 1
        cabecera = f"Prueba {numero}/{total * len(SEMILLAS)} | {nombre} | semilla {semilla}"

        # Si la ejecución ya existe, recuperamos su historial. Si hace falta, entrenamos esa semilla.
        if ruta.is_file():
            print(f"{cabecera} | historial guardado", flush=True)
            informe = json.loads(ruta.read_text(encoding="utf-8"))
        elif SOLO_GRAFICAS:
            pendientes.append(f"{nombre}/semilla_{semilla}")
            continue
        else:
            # Podemos reutilizar una prueba antigua si coinciden todos sus ajustes y conserva los modelos.
            anterior = buscar_historial_anterior(nombre, config, semilla) if not carpeta.exists() else None
            if anterior is not None:
                origen, informe = anterior
                resumir_prueba(origen / FICHERO_HISTORIAL, informe, config, semilla)
                copytree(origen, carpeta)
                print(f"{cabecera} | historial y modelos reutilizados", flush=True)
            else:
                print(cabecera, flush=True)
                informe = entrenar_prueba(config, semilla, carpeta, numero, total * len(SEMILLAS))
        por_semilla.append(resumir_prueba(ruta, informe, config, semilla))

    if pendientes:
        return None, pendientes
    # Tomamos la mejor validación de cada semilla y promediamos estas métricas entre las tres.
    # La desviación típica del retorno indica cuánto varían los retornos medios entre semillas.
    validaciones = [prueba["validacion_mejor"] for prueba in por_semilla]
    retornos = [punto["retorno_medio"] for punto in validaciones]
    return {
        "batch_size": minilote, "gamma": gamma, "semillas": por_semilla,
        "validacion_mejor": {
            "exitos": mean(punto["exitos"] for punto in validaciones),
            "choques": mean(punto["choques"] for punto in validaciones),
            "retorno_medio": mean(retornos),
            "retorno_desviacion": stdev(retornos),
            "num_episodios": config_base["validacion"]["episodios"],
        },
    }, []


def main():
    """Prueba primero varios valores de gamma y después varios tamaños de minilote."""
    salida = SALIDA.resolve()
    config_base = cargar_configuracion_base()
    minilote_base = config_base["sac"]["batch_size"]
    gamma_base = config_base["sac"]["gamma"]
    minilotes = sorted({*MINILOTES, minilote_base})
    gammas = sorted({*GAMMAS, gamma_base})
    # La combinación ganadora de gamma con el minilote base se usa también en la segunda fase.
    total = len(minilotes) + len(gammas) - 1

    barrido_gamma = []
    pendientes = []
    # Primera fase. Mantenemos fijo el minilote mientras probamos distintos valores de gamma.
    for indice, gamma in enumerate(gammas, 1):
        prueba, faltan = ejecutar_prueba(config_base, salida, minilote_base, gamma, indice, total)
        if prueba is None:
            pendientes.extend(faltan)
        else:
            barrido_gamma.append(prueba)

    minilote_ganador = gamma_ganador = None
    barrido_minilote = []
    if not pendientes:
        # Elegimos gamma por validación y, en caso de empate completo, damos prioridad al valor base.
        ganadora = max(barrido_gamma, key=lambda prueba: (
            exp.puntuacion_validacion(prueba["validacion_mejor"]), prueba["gamma"] == gamma_base,
        ))
        gamma_ganador = ganadora["gamma"]
        print(f"Mejor gamma en validación: {gamma_ganador:g}. Se fija para el barrido de minilote.",
              flush=True)
        # Segunda fase. Fijamos el gamma ganador y variamos el tamaño del minilote.
        barrido_minilote.append(ganadora)
        otros_minilotes = [minilote for minilote in minilotes if minilote != minilote_base]
        for indice, minilote in enumerate(otros_minilotes, len(gammas) + 1):
            prueba, faltan = ejecutar_prueba(config_base, salida, minilote, gamma_ganador, indice, total)
            if prueba is None:
                pendientes.extend(faltan)
            else:
                barrido_minilote.append(prueba)
        if not pendientes:
            # Aplicamos el mismo criterio de validación para elegir el minilote.
            minilote_ganador = max(barrido_minilote, key=lambda prueba: (
                exp.puntuacion_validacion(prueba["validacion_mejor"]), prueba["batch_size"] == minilote_base,
            ))["batch_size"]
            print(f"Mejor configuración en validación: minilote {minilote_ganador}, gamma {gamma_ganador:g}",
                  flush=True)

    resultados = barrido_gamma + [
        prueba for prueba in barrido_minilote if prueba["batch_size"] != minilote_base
    ]
    if not resultados:
        raise SystemExit(f"No hay historiales del barrido en {salida}.")

    salida.mkdir(parents=True, exist_ok=True)
    resumen = {
        "orden": ["gamma", "batch_size"],
        "semillas": list(SEMILLAS),
        "configuracion_base": config_base, "pruebas": resultados, "pendientes": pendientes,
        "minilote_ganador": minilote_ganador, "gamma_ganador": gamma_ganador,
    }
    (salida / "resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    retornos = [prueba["validacion_mejor"]["retorno_medio"] for prueba in resultados]
    minimo, maximo = min(retornos), max(retornos)
    limites = (minimo - 0.5, maximo + 0.5) if minimo == maximo else (minimo, maximo)
    guardar_heatmap(salida / "barrido_gamma.png", barrido_gamma, "gamma", gammas,
                    "Barrido de gamma", "Gamma", f"Minilote fijo = {minilote_base}", gamma_base, limites)
    if gamma_ganador is not None:
        gamma_fijo = str(gamma_ganador).replace(".", ",")
        guardar_heatmap(salida / "barrido_minilote.png", barrido_minilote, "batch_size", minilotes,
                        "Barrido del minilote", "Tamaño del minilote",
                        f"Gamma fijo = {gamma_fijo}", minilote_base, limites)
    else:
        print("El barrido del minilote empieza cuando estén completas las pruebas de gamma.")

    print(f"Resumen y gráficas guardados en {salida}")
    if pendientes:
        print(f"Pruebas pendientes: {', '.join(pendientes)}")


if __name__ == "__main__":
    main()
