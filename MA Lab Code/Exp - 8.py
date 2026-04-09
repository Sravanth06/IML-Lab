import numpy as np

# Dataset
data_points = {
    'A': 2,
    'B': 4,
    'C': 5,
    'D': 10,
    'E': 12
}

# Initial medoids
medoids = [2, 10]

# Distance function (absolute distance for 1D data)
def calculate_distance(p1, p2):
    return abs(p1 - p2)

# Step 1: Assign points to nearest medoid
clusters = {m: [] for m in medoids}

for label, point in data_points.items():
    distances = {m: calculate_distance(point, m) for m in medoids}
    closest_medoid = min(distances, key=distances.get)
    
    clusters[closest_medoid].append((label, point))
    
    print(f"Point {label} ({point}) distances: {distances} -> Assigned to medoid {closest_medoid}")

# Step 2: Calculate cluster cost
total_cost = 0

for medoid, points_in_cluster in clusters.items():
    cluster_cost = 0
    print(f"\nCluster for medoid {medoid}:")
    
    for label, point in points_in_cluster:
        dist = calculate_distance(point, medoid)
        cluster_cost += dist
        print(f"Point {label} ({point}), Distance to medoid {medoid}: {dist}")
    
    print(f"Cluster cost: {cluster_cost}")
    total_cost += cluster_cost

print(f"\nTotal cost for this configuration: {total_cost}")