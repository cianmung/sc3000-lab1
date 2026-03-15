import json
import heapq

def task2_ucs(G, Dist, Cost, start='1', end='50', budget=287932):
    # Priority queue: (distance, current_node, path, accumulated_cost)
    pq = [(0, start, [start], 0)]
    best_costs = {}

    while pq:
        curr_dist, curr_node, path, curr_cost = heapq.heappop(pq)

        # Prune paths that exceed the energy budget
        if curr_cost > budget:
            continue
            
        if curr_node == end:
            return path, curr_dist, curr_cost

        # Only revisit a node if we found a path to it that costs less energy
        if curr_node in best_costs and best_costs[curr_node] <= curr_cost:
            continue
        best_costs[curr_node] = curr_cost

        for neighbor in G.get(curr_node, []):
            edge_key = f"{curr_node},{neighbor}"
            if edge_key not in Dist: edge_key = f"{neighbor},{curr_node}"
            
            new_dist = curr_dist + Dist.get(edge_key, 0)
            new_cost = curr_cost + Cost.get(edge_key, 0)
            
            if new_cost <= budget:
                heapq.heappush(pq, (new_dist, neighbor, path + [neighbor], new_cost))
                
    return None, -1, -1

if __name__ == "__main__":
    print("Loading data for Task 2...")
    with open('G.json', 'r') as f: G_data = json.load(f)
    with open('Dist.json', 'r') as f: Dist_data = json.load(f)
    with open('Cost.json', 'r') as f: Cost_data = json.load(f)

    # Energy budget is 287932, nodes are '1' and '50' 
    path, dist, cost = task2_ucs(G_data, Dist_data, Cost_data, start='1', end='50', budget=287932)

    if path:
        print(f"Shortest path: {'->'.join(path)}.")
        print(f"Shortest distance: {dist}.")
        print(f"Total energy cost: {cost}.")
    else:
        print("No path found.")