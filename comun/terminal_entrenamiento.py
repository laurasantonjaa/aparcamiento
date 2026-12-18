"""Mensajes de entrenamiento compartidos por DQN, PPO y SAC."""

from time import perf_counter


def formato_tiempo(segundos):
    horas, resto = divmod(round(segundos), 3600)
    minutos, segundos = divmod(resto, 60)
    return f"{horas:02d}:{minutos:02d}:{segundos:02d}"


def mostrar_inicio(nombre, semillas, pasos, configuracion):
    lista = ", ".join(map(str, semillas))
    print(f"{nombre} | Semillas {lista} | {pasos} pasos por semilla")
    print(f"Configuración | {configuracion}", flush=True)


def mostrar_fin(nombre, total, inicio):
    duracion = formato_tiempo(perf_counter() - inicio)
    print(f"{nombre} | Entrenamiento terminado | {total}/{total} semillas | tiempo total {duracion}", flush=True)


class Progreso:
    def __init__(self, semilla, indice, total, pasos):
        self.semilla = semilla
        self.pasos = pasos
        self.inicio = perf_counter()
        self.ancho = 0
        print(f"\nSemilla {semilla} ({indice}/{total})", flush=True)

    def actualizar(self, paso, exitos, episodios, nueva_linea):
        llenos = 30 * paso // self.pasos
        barra = "#" * llenos + "-" * (30 - llenos)
        restante = self.segundos() * (self.pasos - paso) / paso
        estimacion = ("~" if paso < self.pasos else " ") + formato_tiempo(restante)
        linea = (f"Semilla {self.semilla} | [{barra}] {paso:>{len(str(self.pasos))}}/{self.pasos} "
                 f"({paso / self.pasos:4.0%}) | quedan {estimacion} | aparcamientos {exitos}/{episodios}")
        print("\r" + linea.ljust(self.ancho), end="\n" if nueva_linea else "", flush=True)
        self.ancho = 0 if nueva_linea else len(linea)

    def validar(self, punto, escenarios):
        paso = punto["paso"]
        print(f"Validación | semilla {self.semilla} | paso {paso:>{len(str(self.pasos))}}/{self.pasos} "
              f"| aparcamientos {punto['exitos']}/{escenarios} | choques {punto['choques']} "
              f"| retorno medio {punto['retorno_medio']:.2f}", flush=True)

    def segundos(self):
        return perf_counter() - self.inicio

    def terminar(self):
        print(f"Semilla {self.semilla} terminada | tiempo {formato_tiempo(self.segundos())}", flush=True)
