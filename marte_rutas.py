# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Proyecto 1 Algoritmos de búsqueda ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------
# Abigail Godoy Araujo A01709167
# Montserrat Carrera Leal A01713040

# Implementación de algoritmos de búsqueda para encontrar la ruta más corta en un mapa de Marte

# ──୨ৎ Importar librerías ୨ৎ ──
import numpy as np
import heapq
import math
from collections import deque
import time
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ──୨ৎ Importar mapa ୨ৎ ──
mars_map = np.load("mars_map.npy")
rows, cols = mars_map.shape

masked = np.ma.masked_where(mars_map == -1, mars_map)
cmap = plt.cm.plasma.copy()

# Para el MENU
# Ver mapa inicial
# Probar casos
# Regresar al menú principal
# Seleccione el caso a ejecutar
# Ingrese la altura máxima
#  (ejecutar) -> Ver plot o volver al menú

# Parámetros
# ──୨ৎ MAX_SLOPE ୨ৎ ──
# MAX_SLOPE = 0.3

# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Casos de prueba ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------

caso0 = "Caso 0 (700, 500) -> (900, 600)\nDistancia: 200 metros"
start_0 = (700, 500)
goal_0 = (900, 600)

caso1 = "Caso 1 (1070, 400) -> (1230, 520)\nDistancia: 160 metros"
start_1 = (1070, 400)
goal_1 = (1230, 520)

caso2 = "Caso 2 (1700, 600) -> (500, 780)\nDistancia: 1280 metros"
start_2 = (1700, 600)
goal_2 = (780, 500)

caso3 = "Caso 3 (1670, 470) -> (140, 300)\nDistancia: 1530 metros"
start_3 = (1670, 470)
goal_3 = (140, 300)

casos = [caso0, caso1, caso2, caso3]
start_casos = [start_0, start_1, start_2, start_3]
goal_casos = [goal_0, goal_1, goal_2, goal_3]

# seleccionamos el caso a ejecutar
#start = start_3
#goal = goal_3
#caso = caso3

# Posibles movimientos en el mapa (helper)
moves = [(-1,0),(1,0),(0,-1),(0,1),
         (-1,-1),(-1,1),(1,-1),(1,1)]

# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Algoritmos de búsqueda ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------
# ˖𓍢ִ໋❀ Validar movimiento (restricciones)
def valid_move(current, neighbor, max_slope):
    r, c = neighbor
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return False
    if mars_map[r][c] == -1:
        return False
    if abs(mars_map[current] - mars_map[neighbor]) > max_slope:
        return False
    return True

# ˖𓍢ִ໋❀ Heurística
def heuristic(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

# ˖𓍢ִ໋❀ BFS
def bfs(start, goal, max_slope):
    queue = deque([start])
    visited = set([start])
    parent = {}

    while queue:
        current = queue.popleft()
        if current == goal:
            return parent, visited

        for move in moves:
            neighbor = (current[0]+move[0], current[1]+move[1])
            if neighbor not in visited and valid_move(current, neighbor, max_slope):
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)
    return None, visited

# ˖𓍢ִ໋❀ DFS
def dfs(start, goal, max_slope):
    stack = [start]
    visited = set([start])
    parent = {}

    while stack:
        current = stack.pop()
        if current == goal:
            return parent, visited

        for move in moves:
            neighbor = (current[0]+move[0], current[1]+move[1])
            if neighbor not in visited and valid_move(current, neighbor, max_slope):
                visited.add(neighbor)
                parent[neighbor] = current
                stack.append(neighbor)
    return None, visited

# ˖𓍢ִ໋❀ Greedy
def greedy(start, goal, max_slope):
    pq = []
    heapq.heappush(pq, (heuristic(start, goal), start))
    visited = set([start])
    parent = {}

    while pq:
        _, current = heapq.heappop(pq)
        if current == goal:
            return parent, visited

        for move in moves:
            neighbor = (current[0]+move[0], current[1]+move[1])
            if neighbor not in visited and valid_move(current, neighbor, max_slope):
                visited.add(neighbor)
                parent[neighbor] = current
                heapq.heappush(pq, (heuristic(neighbor, goal), neighbor))

    return None, visited

# ˖𓍢ִ໋❀ A*
def a_star(start, goal, max_slope):
    pq = []
    heapq.heappush(pq, (0, start))
    g_cost = {start: 0}
    parent = {}
    visited = set([start])

    while pq:
        _, current = heapq.heappop(pq)
        if current == goal:
            return parent, visited

        for move in moves:
            neighbor = (current[0]+move[0], current[1]+move[1])
            if not valid_move(current, neighbor, max_slope):
                continue

            tentative_g = g_cost[current] + heuristic(current, neighbor)

            if neighbor not in g_cost or tentative_g < g_cost[neighbor]:
                g_cost[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(pq, (f, neighbor))
                parent[neighbor] = current
                visited.add(neighbor)

    return None, visited

# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ Funciones auxiliares ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------
# ˚˖𓍢ִ໋ Calcular la longitud de la ruta
def path_length(parent, start, goal):
    if parent is None:
        return None
    if goal not in parent and goal != start:
        return None
    node = goal
    length = 0
    while node != start:
        node = parent.get(node)
        if node is None:
            return None
        length += 1
    return length

# ------------------------------------------------------------
# ˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ   PLOTS    ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋
# ------------------------------------------------------------
# ˚˖𓍢ִ໋ Plot del mapa
def plot_map(mars_map):
    plt.figure(figsize=(10, 8))
    plt.imshow(masked, cmap=cmap, interpolation="nearest")
    plt.title("Mapa de Marte")
    plt.colorbar(label="altura")
    cmap.set_bad(color="lightgray")
    plt.show()
    print("Shape del mapa:", mars_map.shape)

# ˚˖𓍢ִ໋  Plot para ver qué puntos ha visitado cada algoritmo ˚˖𓍢ִ໋ 
def plot_visited_all(masked, start, goal, visited_by_algo, title, stride=20, cmap=cmap):
    plt.figure(figsize=(10, 8))
    plt.imshow(masked, cmap=cmap, interpolation="nearest")
    plt.title(title)
    plt.colorbar(label="altura")
    markers = {"BFS": ".", "DFS": "x", "GREEDY": "+", "A*": "1"}
    # stride es para que plotee solo el n punto cada ciertos puntos, si no no se ven
    size = 1
    for name, visited in visited_by_algo.items():
        pts = list(visited)
        pts = pts[::stride] if stride > 1 else pts
        ys = [p[0] for p in pts]
        xs = [p[1] for p in pts]
        # Puntos visitados
        plt.scatter(xs, ys, s=size, marker=markers.get(name, "."), label=name)

    plt.scatter(start[1], start[0], s=120, marker="o", edgecolors="black", linewidths=1.5, label="Start")
    plt.scatter(goal[1], goal[0], s=160, marker="*", edgecolors="black", linewidths=1.5, label="Goal")
    plt.legend()

    # MOSTRAR PLOT
    plt.show()

# ------------------------------------------------------------

# ------------------------------------------------------------

# ------------------------------------------------------------
#   ˚˖𓍢ִ໋──˚˖˚𓍢ִ໋──˚˖˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ MAIN ୨ৎ ──˚˖𓍢ִ𓍢ִ໋──˚˖˚𓍢ִ໋──˚˖𓍢ִ໋˚𓍢ִ໋──˚˖𓍢ִ໋
# ------------------------------------------------------------
def main():
    print("--------------------------------")
    print("Bienvenido al proyecto de algoritmos de búsqueda")
    print("--------------------------------")
    print("1. Ver mapa inicial")
    print("2. Probar casos")
    print("3. Regresar al menú principal")
    print("4. Salir")
    opcion = int(input("Ingrese el número de la opción: "))
    if opcion == 1:
        plot_map(mars_map)
        print("cerrando mapa...\n\n")
        main()
    elif opcion == 2:
        print("\n\n˚˖𓍢ִ໋──˚˖𓍢ִ໋❀──୨ৎ   Rutas    ୨ৎ ──˚˖𓍢ִ໋❀──˚˖𓍢ִ໋")
        print("\nSeleccione el caso a ejecutar:")
        print("0. Caso 0 (700, 500) -> (900, 600)\nDistancia: 200 metros")
        print("1. Caso 1 (1070, 400) -> (1230, 520)\nDistancia: 160 metros")
        print("2. Caso 2 (1700, 600) -> (500, 780)\nDistancia: 1280 metros")
        print("3. Caso 3 (1670, 470) -> (140, 300)\nDistancia: 1530 metros")
        caso = int(input("Ingrese el número del caso: "))
        start = start_casos[caso]
        goal = goal_casos[caso]
        caso = casos[caso]
        max_slope = float(input("Ingrese la altura máxima: "))
        #
        print("Ejecutando algoritmos para el caso", caso, "con MAX_SLOPE =", max_slope, "\n")
        #  ˚˖𓍢ִ໋ BFS
        start_time = time.time()
        p_bfs, v_bfs = bfs(start, goal, max_slope)
        end_time = time.time()
        print("Distancia BFS:", path_length(p_bfs, start, goal))
        print(f"Tiempo de ejecución BFS: {end_time - start_time} segundos\n")
        #˚˖𓍢ִ໋ DFS
        start_time = time.time()
        p_dfs, v_dfs = dfs(start, goal, max_slope)
        end_time = time.time()
        print("Distancia DFS:", path_length(p_dfs, start, goal))
        print(f"Tiempo de ejecución DFS: {end_time - start_time} segundos\n")
        #   ˚˖𓍢ִ໋  GREEDY
        start_time = time.time()
        p_greedy, v_greedy = greedy(start, goal, max_slope)
        end_time = time.time()
        print("Distancia GREEDY:", path_length(p_greedy, start, goal))
        print(f"Tiempo de ejecución GREEDY: {end_time - start_time} segundos\n")
        #   ˚˖𓍢ִ໋  A*
        start_time = time.time()
        p_astar, v_astar = a_star(start, goal, max_slope)
        end_time = time.time()
        print("Distancia A*:", path_length(p_astar, start, goal))
        print(f"Tiempo de ejecución A*: {end_time - start_time} segundos\n")
        #   ˚˖𓍢ִ໋  Puntos visitados para el plot
        visited_by_algo = {
            "BFS": v_bfs,
            "DFS": v_dfs,
            "GREEDY": v_greedy,
            "A*": v_astar
        }
        #  ˚˖𓍢ִ໋  MOSTRAR PLOT DE PUNTOS VISITADO
        verplot = input("¿Desea ver el plot? (s/n): ")
        if verplot == "s":
            plot_visited_all(masked, start, goal, visited_by_algo, f"{caso} | visitados", stride=100)
        else:
            print("No se mostrará el plot")
        print("¿Desea volver al menú principal? (s/n): ")
        volver = input("Sí o no?: ")
        if volver == "s":
            main()
        else:
            print("Gracias por usar el programa")
    elif opcion == 3:
        main()
    elif opcion == 4:
        print("Gracias por usar el programa")
        exit()
    else:
        print("Opción inválida")
        main()

if __name__ == "__main__":
    main()
# ------------------------------------------------------------
