import json
import math
import heapq

def get_heuristic(curr_node, end_node, Coord):
    # Calculates the straight-line distance between two points
    x1, y1 = Coord[curr_node]
    x2, y2 = Coord[end_node]
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

def task3_astar(G, Coord, Dist, Cost, start='1', end='50', budget=287932):
    start_h = get_heuristic(start, end, Coord)
    # Priority queue: (f_score, g_score, current_node, path, accumulated_cost)
    pq = [(start_h, 0, start, [start], 0)]
    best_costs = {}

    while pq:
        f_score, g_score, curr_node, path, curr_cost = heapq.heappop(pq)

        if curr_cost > budget:
            continue

        if curr_node == end:
            return path, g_score, curr_cost

        if curr_node in best_costs and best_costs[curr_node] <= curr_cost:
            continue
        best_costs[curr_node] = curr_cost

        for neighbor in G.get(curr_node, []):
            edge_key = f"{curr_node},{neighbor}"
            if edge_key not in Dist: edge_key = f"{neighbor},{curr_node}"
            
            new_g = g_score + Dist.get(edge_key, 0)
            new_cost = curr_cost + Cost.get(edge_key, 0)
            
            if new_cost <= budget:
                h_score = get_heuristic(neighbor, end, Coord)
                new_f = new_g + h_score
                heapq.heappush(pq, (new_f, new_g, neighbor, path + [neighbor], new_cost))
                
    return None, -1, -1

if __name__ == "__main__":
    print("Loading data for Task 3...")
    with open('G.json', 'r') as f: G_data = json.load(f)
    with open('Coord.json', 'r') as f: Coord_data = json.load(f)
    with open('Dist.json', 'r') as f: Dist_data = json.load(f)
    with open('Cost.json', 'r') as f: Cost_data = json.load(f)

    path, dist, cost = task3_astar(G_data, Coord_data, Dist_data, Cost_data, start='1', end='50', budget=287932)

    if path:
        print(f"Shortest path: {'->'.join(path)}.")
        print(f"Shortest distance: {dist}.")
        print(f"Total energy cost: {cost}.")
    else:
        print("No path found.")