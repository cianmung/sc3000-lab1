import json
import collections

def task2_bfs(G, Dist, Cost, start='1', end='50', budget=287932):
    # Queue for BFS: (current_node, path, accumulated_distance, accumulated_cost)
    queue = collections.deque([(start, [start], 0, 0)])
    
    # Track the minimum cost to reach a node to prevent infinite loops and memory explosion
    best_costs = {start: 0}

    while queue:
        curr_node, path, curr_dist, curr_cost = queue.popleft()

        # Return the FIRST path found that reaches the end within budget
        if curr_node == end:
            return path, curr_dist, curr_cost

        for neighbor in G.get(curr_node, []):
            edge_key = f"{curr_node},{neighbor}"
            if edge_key not in Dist: edge_key = f"{neighbor},{curr_node}"
            
            new_dist = curr_dist + Dist.get(edge_key, 0)
            new_cost = curr_cost + Cost.get(edge_key, 0)
            
            # Only explore if it is within the energy budget
            if new_cost <= budget:
                if neighbor not in best_costs or new_cost < best_costs[neighbor]:
                    best_costs[neighbor] = new_cost
                    queue.append((neighbor, path + [neighbor], new_dist, new_cost))

    return None, -1, -1

if __name__ == "__main__":
    print("Loading data for BFS...")
    with open('G.json', 'r') as f: G_data = json.load(f)
    with open('Dist.json', 'r') as f: Dist_data = json.load(f)
    with open('Cost.json', 'r') as f: Cost_data = json.load(f)

    print("Running BFS... (This might take a moment depending on the path)")
    path, dist, cost = task2_bfs(G_data, Dist_data, Cost_data, start='1', end='50', budget=287932)

    if path:
        print(f"Shortest path: {'->'.join(path)}.")
        print(f"Shortest distance: {dist}.")
        print(f"Total energy cost: {cost}.")
    else:
        print("No path found within budget.")