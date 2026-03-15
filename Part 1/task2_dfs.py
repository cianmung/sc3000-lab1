import json

def task2_dfs(G, Dist, Cost, start='1', end='50', budget=287932):
    # Stack for DFS: (current_node, path, accumulated_distance, accumulated_cost)
    stack = [(start, [start], 0, 0)]
    
    # Track minimum costs to prevent getting stuck in deep loops
    best_costs = {start: 0}

    while stack:
        # Pop from the end of the list to behave like a LIFO stack
        curr_node, path, curr_dist, curr_cost = stack.pop()

        # Return the FIRST path found that reaches the end within budget
        if curr_node == end:
            return path, curr_dist, curr_cost

        for neighbor in G.get(curr_node, []):
            edge_key = f"{curr_node},{neighbor}"
            if edge_key not in Dist: edge_key = f"{neighbor},{curr_node}"
            
            new_dist = curr_dist + Dist.get(edge_key, 0)
            new_cost = curr_cost + Cost.get(edge_key, 0)
            
            if new_cost <= budget:
                if neighbor not in best_costs or new_cost < best_costs[neighbor]:
                    best_costs[neighbor] = new_cost
                    stack.append((neighbor, path + [neighbor], new_dist, new_cost))

    return None, -1, -1

if __name__ == "__main__":
    print("Loading data for DFS...")
    with open('G.json', 'r') as f: G_data = json.load(f)
    with open('Dist.json', 'r') as f: Dist_data = json.load(f)
    with open('Cost.json', 'r') as f: Cost_data = json.load(f)

    print("Running DFS...")
    path, dist, cost = task2_dfs(G_data, Dist_data, Cost_data, start='1', end='50', budget=287932)

    if path:
        print(f"Shortest path: {'->'.join(path)}.")
        print(f"Shortest distance: {dist}.")
        print(f"Total energy cost: {cost}.")
    else:
        print("No path found within budget.")