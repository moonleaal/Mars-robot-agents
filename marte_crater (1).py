# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Proyecto 2 Descenso al cráter ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------
# Abigail Godoy Araujo A01709167
# Montserrat Carrera Leal A01713040

import numpy as np
import random
import math
import matplotlib.pyplot as plt

# ──୨ৎ Cargar mapa ୨ৎ ──
# Primero cargamos el mapa procesado
map_data = np.load("crater_map.npy")
# Observamos las dimensiones del mapa (para saber qué puntos están disponibles)
print("Shape del mapa:", map_data.shape)
pixel_size = 10.045  # metros por pixel


# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ ALGORITMOS DE BÚSQUEDA ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------

# ---------------------
# ˖𓍢ִ໋❀ Greedy Search ৎ ─
# ---------------------
def greedy_descent(map_data, start_x_m, start_y_m, max_step=2.0):

# Convertisr los metros del mapa a los índices
    col = int(start_x_m / pixel_size)
    row = int(start_y_m / pixel_size)

# Posición inicial
    print("Posición inicial (row, col):", row, col)

    path = []
    current_row, current_col = row, col

    while True:

        current_height = map_data[current_row, current_col]
        path.append((current_row, current_col))

        best_neighbor = None
        best_height = current_height

        # revisar los 8 vecinos, que es lo que se pide
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:

                if dr == 0 and dc == 0:
                    continue

                nr = current_row + dr
                nc = current_col + dc

                # verificar los límites del mapa
                if nr < 0 or nc < 0 or nr >= map_data.shape[0] or nc >= map_data.shape[1]:
                    continue

                neighbor_height = map_data[nr, nc]
                
                # evitar pixeles inválidos
                if neighbor_height == -1:
                    continue

                # Aplicar la restricción de diferencia máxima de 2 metros
                # calculamos la distancia (diagonal o cardinal)
                if dr != 0 and dc != 0:
                    distance = pixel_size * math.sqrt(2)
                else:
                    distance = pixel_size

                # Calcular pendiente (slope = altura / distancia)
                slope = abs(neighbor_height - current_height) / distance

                # aplicamos la restricción de la pendiente máxima
                if slope <= max_step:
                    if neighbor_height < best_height:
                        best_height = neighbor_height
                        best_neighbor = (nr, nc)
        # si no encontró mejora, se detiene
        if best_neighbor is None:
            break
        current_row, current_col = best_neighbor

    return path


def run_greedy_descent(start_x_m=3350, start_y_m=5800, max_step=2.0):
    path = greedy_descent(map_data, start_x_m, start_y_m, max_step)

    final_row, final_col = path[-1]
    final_height = map_data[final_row, final_col]

    print("Posición inicial:", start_x_m, start_y_m)
    print("Número de pasos:", len(path))
    print("Altura final alcanzada:", final_height)

    return path, final_height


# ----------------------------------
# ˖˚˖𓍢ִ໋❀─𓍢ִ໋❀ Recocido Simulado ৎ ─˚˖𓍢ִ໋
# ----------------------------------
def recocido_simulado(start_x_m, start_y_m, T_inicial, enfriamiento, T_min, max_iter):

    col = int(start_x_m / pixel_size)
    row = int(start_y_m / pixel_size)

    map_data = np.load("crater_map.npy")
    # Observamos las dimensiones del mapa
    print("Shape del mapa:", map_data.shape)

    print("Posición inicial (row, col):", row, col)

    # ˖𓍢ִ໋❀ Constantes
    # agregamos la posición actual a la ruta recorrida
    path = [(row, col)]
    altura_actual = map_data[row, col]

    # T es la "temperatura" que es qué tan probable es escoger peores opciones
    T = T_inicial
    iteraciones = 0

    while T > T_min and iteraciones < max_iter:

        # PRIMERO: escogemos los vecinos válidos, los juntamos
        vecinos_validos = []

        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr = row + dr
                nc = col + dc

                # checar que esté dentro del mapa
                if nr < 0 or nc < 0 or nr >= map_data.shape[0] or nc >= map_data.shape[1]:
                    continue
                altura_vecino = map_data[nr, nc]

                if altura_vecino == -1:
                    continue

                # Calcular distancia (diagonal o cardinal)
                if dr != 0 and dc != 0:
                    distance = pixel_size * math.sqrt(2)
                else:
                    distance = pixel_size

                # Calcular pendiente (slope = delta_height / delta_distance)
                slope = (altura_vecino - altura_actual) / distance

                # si cumple con la condición podríamos escogerlo
                if abs(slope) <= 2.0:
                    vecinos_validos.append((nr, nc, altura_vecino, slope))

        # si no hay vecinos válidos, se detiene
        if not vecinos_validos:
            break

        # escogemos un vecino de forma aleatoria
        nr, nc, altura_vecino, slope = random.choice(vecinos_validos)

        # Finalmente aplicamos la regla del recocido simulado
        # Usamos la pendiente 
        if slope < 0:  # si es mejor (bajamos) siempre lo escogemos
            row, col = nr, nc
            altura_actual = altura_vecino
            path.append((row, col))
        else:
            # si es peor podríamos aceptarlo (con cierta probabilidad)
            # probabilidad es e^(-slope / T)
            prob = math.exp(-slope / T)
            if random.random() < prob:
                row, col = nr, nc
                altura_actual = altura_vecino
                path.append((row, col))

         # si no se acepta, no nos movemos (podríamos escoger otro vecino)

         # enfriamos la probabilidad
        T *= enfriamiento
        iteraciones += 1

    return path, altura_actual


def run_recocido_simulado(start_x=3300, start_y=5700,
                          T_inicial=100.0, enfriamiento=0.99,
                          T_min=0.01, max_iter=10000):
    
    path, altura_actual = recocido_simulado(
        start_x, start_y, T_inicial, enfriamiento, T_min, max_iter
    )

    # Posiciones de prueba
    posiciones_prueba = [
    (3350, 5800),  # Prueba 1
    (3300, 5700),  # Prueba 2
    (3400, 5900),  # Prueba 3
    (3000, 6000),  # Prueba 4
    (3600, 5500),  # Prueba 5
    (3200, 6100),  # Prueba 6
    ]

    final_row, final_col = path[-1]
    altura_final = map_data[final_row, final_col]

    print("Posición inicial:", start_x, start_y)
    print("Número de pasos:", len(path))
    print("Altura final alcanzada:", altura_final)

    return path, altura_final


# ------------------------------------------------------------
# ˖𓍢ִ໋❀ PLOT ৎ ─
#------------------------------------------------------------
def plot_path(path, title="Ruta encontrada"):
    plt.figure(figsize=(8, 8))
    plt.imshow(map_data, cmap="plasma", origin="upper")
    plt.colorbar(label="Altura")
    plt.title(title)

    ys = [p[0] for p in path]
    xs = [p[1] for p in path]

    plt.plot(xs, ys, marker="o", markersize=2)
    plt.scatter(xs[0], ys[0], marker="o", s=80, label="Inicio")
    plt.scatter(xs[-1], ys[-1], marker="*", s=120, label="Final")
    plt.legend()
    plt.show()

# ------------------------------------------------------------
# ˖𓍢ִ໋❀ Para el MENÚ ৎ ─
# ------------------------------------------------------------
def preguntar_plot():
    ver_plot = input("¿Desea ver el plot? (s/n): ").strip().lower()
    return ver_plot == "s"

def pedir_punto_o_default(default_x, default_y):
    opcion = input("¿Usar punto por default? (s/n): ").strip().lower()

    if opcion == "s":
        return default_x, default_y

    x = float(input("Ingrese start_x en metros: "))
    y = float(input("Ingrese start_y en metros: "))
    return x, y


# ------------------------------------------------------------
# ˖𓍢ִ໋❀ MAIN ৎ ─
# ------------------------------------------------------------
def main():
    while True:
        print("\n--------------------------------------------------------")
        print("˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Proyecto 2 - Descenso al cráter ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋")
        print("--------------------------------------------------------")
        print("1. Run Búsqueda Codiciosa (Greedy)")
        print("2. Run recocido simulado")
        print("3. Correr todos los puntos Recocido Simulado (6)")
        print("4. Salir")

        opcion = input("Ingrese el número de la opción: ").strip()

        if opcion == "1":
            print("\n ˖𓍢ִ໋❀ Greedy Descent ˖𓍢ִ໋❀")
            start_x, start_y = pedir_punto_o_default(3350, 5800)

            path, final_height = run_greedy_descent(start_x, start_y)

            if preguntar_plot():
                plot_path(path, "Greedy Descent")

        elif opcion == "2":
            print("\n ˖𓍢ִ໋❀ Recocido Simulado ˖𓍢ִ໋❀")
            start_x, start_y = pedir_punto_o_default(3300, 5700)

            print("\nIngrese las constantes:")
            T_inicial = float(input("T_inicial (100): "))
            enfriamiento = float(input("Enfriamiento (0.99): "))
            T_min = float(input("T_min (0.01): "))
            max_iter = int(input("Max_iter (1000): "))

            path, final_height = run_recocido_simulado(
                start_x, start_y, T_inicial, enfriamiento, T_min, max_iter
            )

            if preguntar_plot():
                plot_path(path, "Recocido Simulado")

        elif opcion == "3":
            print("\n ˖𓍢ִ໋❀ Run all points ˖𓍢ִ໋❀")

            posiciones_prueba = [
                (3350, 5800),  # Prueba 1
                (3300, 5700),  # Prueba 2
                (3400, 5900),  # Prueba 3
                (3000, 6000),  # Prueba 4
                (3600, 5500),  # Prueba 5
                (3200, 6100),  # Prueba 6
            ]

            print("\nIngrese las constantes:")
            T_inicial = float(input("T_inicial (100): "))
            enfriamiento = float(input("Enfriamiento (0.99): "))
            T_min = float(input("T_min (0.01): "))
            max_iter = int(input("Max_iter (1000): "))

            ver_plot_todos = preguntar_plot()

            for i, (start_x, start_y) in enumerate(posiciones_prueba, 1):
                print("\n--------------------------------")
                print(f"Prueba {i}")
                print("Posición inicial:", start_x, start_y)

                path, final_height = run_recocido_simulado(
                    start_x, start_y, T_inicial, enfriamiento, T_min, max_iter
                )

                if ver_plot_todos:
                    plot_path(path, f"Recocido Simulado - Prueba {i}")

        elif opcion == "4":
            print("˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Gracias por usar el programa ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋")
            break

        else:
            print("Opción inválida")


if __name__ == "__main__":
    main()