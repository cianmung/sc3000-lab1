import json
import heapq

def task1_dijkstra(G, Dist, Cost, start='1', end='50'):
    # Priority queue: (distance, current_node, path, accumulated_cost)
    pq = [(0, start, [start], 0)]
    visited = set()

    while pq:
        curr_dist, curr_node, path, curr_cost = heapq.heappop(pq)

        if curr_node in visited:
            continue
        visited.add(curr_node)

        # Stop when we reach the target node
        if curr_node == end:
            return path, curr_dist, curr_cost

        for neighbor in G.get(curr_node, []):
            if neighbor not in visited:
                edge_key = f"{curr_node},{neighbor}"
                # Handle reverse lookup if the graph is undirected
                if edge_key not in Dist: edge_key = f"{neighbor},{curr_node}"
                
                new_dist = curr_dist + Dist[edge_key]
                new_cost = curr_cost + Cost[edge_key]
                heapq.heappush(pq, (new_dist, neighbor, path + [neighbor], new_cost))
                
    return None, -1, -1

if __name__ == "__main__":
    print("Loading data for Task 1...")
    with open('G.json', 'r') as f: G_data = json.load(f)
    with open('Dist.json', 'r') as f: Dist_data = json.load(f)
    with open('Cost.json', 'r') as f: Cost_data = json.load(f)

    # Starting and ending nodes are '1' and '50' 
    path, dist, cost = task1_dijkstra(G_data, Dist_data, Cost_data, start='1', end='50')

    # Output formatted exactly as required [cite: 74]
    if path:
        print(f"Shortest path: {'->'.join(path)}.")
        print(f"Shortest distance: {dist}.")
        print(f"Total energy cost: {cost}.")
    else:
        print("No path found.")