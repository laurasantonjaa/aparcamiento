# Aparcamiento autónomo mediante aprendizaje por refuerzo

Proyecto de Introducción a la Inteligencia Artificial. Compara tres implementaciones propias en PyTorch de DQN, PPO y SAC con HER en el entorno `parking-v0` de [HighwayEnv](https://highway-env.farama.org/environments/parking/). El objetivo es que un coche aprenda a aparcar en la plaza asignada y evite las colisiones.

| Algoritmo | Tipo de control |
| --- | --- |
| DQN | 9 acciones discretas de aceleración y dirección. |
| PPO | Acciones continuas y observación relativa a la plaza. |
| SAC con HER | Acciones continuas y reutilización de experiencias con metas alternativas. |

## Resultados principales

Cada método se entrenó durante 600.000 pasos de interacción con tres semillas independientes (7, 17 y 27). La validación utiliza cinco escenarios fijos (2000–2004) al principio, cada 10.240 pasos y al finalizar el entrenamiento. Para cada semilla se conserva el modelo que consigue más aparcamientos en validación. En caso de empate, se priorizan menos choques y mayor retorno medio.

Los tres modelos de cada método se evaluaron en 20 escenarios distintos de validación (1000–1019). Un aparcamiento cuenta como éxito cuando el coche aparca sin chocar.

| Método | Aparcamientos | Choques | Retorno medio ± DT |
| --- | ---: | ---: | ---: |
| DQN | 9/60 (15,0 %) | 33/60 | −42,61 ± 44,78 |
| PPO | 53/60 (88,3 %) | 2/60 | −17,95 ± 20,79 |
| SAC con HER | 59/60 (98,3 %) | 1/60 | −6,72 ± 2,01 |
| Aleatorio discreto | 0/20 | 20/20 | −44,35 ± 43,08 |
| Aleatorio continuo | 0/20 | 20/20 | −45,86 ± 41,71 |

DT es la desviación típica del retorno por episodio. La tabla completa, los tiempos y la gráfica conjunta están en [resultados/comparacion_600000](resultados/comparacion_600000).

![Curvas de aprendizaje en validación](resultados/comparacion_600000/aprendizaje_comparado.png)

## Instalación

Las ejecuciones de referencia utilizaron Python 3.12.6 y PyTorch en CPU. Desde la raíz del repositorio en Windows, crea el entorno virtual e instala las dependencias.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

La variante histórica de SAC con Stable-Baselines3 requiere además `stable-baselines3==2.9.2`.

## Ejecutar los algoritmos

Cada algoritmo tiene su propio archivo `config/general_parameters.yaml`. Allí se configuran el presupuesto de pasos, las semillas, los hiperparámetros, los escenarios de validación y test, y la carpeta de salida. Las rutas del YAML son relativas a la carpeta del algoritmo.

### Evaluar los modelos guardados

Con la configuración del repositorio, estos comandos evalúan los modelos de la comparación principal. Cada test vuelve a generar su informe JSON y la gráfica de evaluación.

```powershell
.\.venv\Scripts\python.exe -m algoritmo1.dqn_test
.\.venv\Scripts\python.exe -m algoritmo2.ppo_test
.\.venv\Scripts\python.exe -m algoritmo3.sac_test
```

Para evaluar un modelo concreto, indica su ruta en `test.modelo`. En PPO y SAC también se puede elegir el nombre del archivo de evaluación mediante `test.informe`.

### Entrenar

Antes de iniciar un entrenamiento nuevo, elige una carpeta en `entrenamiento.salida` para guardar esa ejecución.

```powershell
.\.venv\Scripts\python.exe -m algoritmo1.dqn_train
.\.venv\Scripts\python.exe -m algoritmo2.ppo_train
.\.venv\Scripts\python.exe -m algoritmo3.sac_train
```

En cada ejecución se guardan las gráficas, los informes JSON y los modelos `modelo_mejor.pt` y `modelo_final.pt` de cada semilla. Si la carpeta de salida ya existe, el programa permite cancelar o crear una carpeta nueva conservando la anterior como respaldo.

### Comparación y barrido

```powershell
.\.venv\Scripts\python.exe comparar_resultados.py
.\.venv\Scripts\python.exe -m algoritmo3.sac_barrido
```

El comparador genera la tabla CSV y la gráfica de aprendizaje a partir de los informes de los tres métodos. El barrido de SAC usa 40.000 pasos por semilla y valida con los escenarios 3000–3009. Primero varía gamma con un minilote fijo de 128 y después prueba distintos minilotes con el gamma elegido.

El barrido seleccionó gamma 0,95 y minilote 128. La comparación principal de 600.000 pasos corresponde a gamma 0,98 y minilote 128. Se incluyen las nueve configuraciones del barrido con sus historiales y modelos, de modo que el script puede regenerar el resumen y las dos gráficas a partir de las ejecuciones guardadas.

### Demostraciones y ventana 2D

Las demostraciones permiten observar las acciones aleatorias, iniciadas con la semilla 7, y probar a aparcar mediante las flechas del teclado.

```powershell
.\.venv\Scripts\python.exe -m demostraciones.aleatorio_discreto
.\.venv\Scripts\python.exe -m demostraciones.aleatorio_continuo
.\.venv\Scripts\python.exe -m demostraciones.manual_discreto
.\.venv\Scripts\python.exe -m demostraciones.manual_continuo
```

El campo `test.ver_episodios` del YAML controla la visualización de los modelos entrenados.

- `false` ejecuta la evaluación sin ventana.
- `true` reproduce el primer aparcamiento exitoso.
- `en_directo` muestra los intentos durante el test.
- Una semilla como `1004` o una lista como `[1004, 1012]` reproduce esos escenarios.

También hay accesos de entrenamiento, test y demostraciones en «Ejecutar y depurar» de VS Code.

## Estructura del repositorio

```text
algoritmo1/          # DQN, configuración y resultados de referencia
algoritmo2/          # PPO, configuración y resultados de referencia
algoritmo3/          # SAC con HER, barrido y variante histórica de SB3
comun/               # Entorno, experimentos, gráficas y progreso
demostraciones/      # Control aleatorio y manual
resultados/          # Comparaciones conjuntas
comparar_resultados.py
requirements.txt
```

## Evidencias de los experimentos

- [Comparación DQN](algoritmo1/resultados/comparacion_600000), [PPO](algoritmo2/resultados/comparacion_600000) y [SAC](algoritmo3/resultados/comparacion_600000), con las redes y las métricas de las tres semillas.
- [Barrido SAC](algoritmo3/resultados/barrido_40000), con los 27 historiales de las nueve configuraciones y tres semillas.
- [Duración de los episodios PPO](algoritmo2/resultados/comparacion_duracion_semilla17), junto con el [modelo de 20 segundos](algoritmo2/resultados/ppo_juanjo_semilla17) empleado en esa prueba.
- [SAC con HER](algoritmo3/resultados/sac_propio_semilla17) y [sin HER](algoritmo3/resultados/sac_sin_her_semilla17), en la prueba de 40.000 pasos y semilla 17.
- [Comparación entre los mejores modelos y los del último paso](resultados/comparacion_600000/comparacion_checkpoint_final.csv).

## Referencias

- Mnih et al. (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236).
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Haarnoja et al. (2018). [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905).
- Andrychowicz et al. (2017). [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495).
