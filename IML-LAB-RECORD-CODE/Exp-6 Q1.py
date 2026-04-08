import numpy as np
import matplotlib.pyplot as plt

data_points = np.array([
    [2, 3],  
    [3, 4],  
    [6, 6], 
    [7, 7]   
])

k = 2     

centroids = np.array([data_points[0], data_points[3]]) 

print("K-Means Clustering Iterations:")
print("-" * 40)
print(f"Initial Centroids: C1={centroids[0]}, C2={centroids[1]}\n")

max_iterations = 10 
for iteration in range(max_iterations):
    print(f"Iteration {iteration + 1}:")

    distances = np.array([np.linalg.norm(data_points - centroid, axis=1) for centroid in centroids])
    cluster_assignments = np.argmin(distances, axis=0)

    print(f"  Data Point Assignments: {cluster_assignments} (0 for C1, 1 for C2)")

    new_centroids = np.array([data_points[cluster_assignments == i].mean(axis=0) if np.any(cluster_assignments == i) else centroids[i] for i in range(k)])

    print(f"  New Centroids: C1={new_centroids[0]}, C2={new_centroids[1]}")

    if np.allclose(centroids, new_centroids):
        print("  Centroids converged. Stopping iterations.")
        break
    centroids = new_centroids
    print("\n" + "-" * 40 + "\n")

print("\nFinal Clustering Result:")
print(f"Final Centroids: C1={centroids[0]}, C2={centroids[1]}")
print(f"Final Cluster Assignments: {cluster_assignments}")


plt.figure(figsize=(8, 6))
colors = ['r', 'g']
markers = ['o', 's']
point_names = ['a', 'b', 'c', 'd']

for i in range(k):
    cluster_points_indices = np.where(cluster_assignments == i)[0]
    cluster_points = data_points[cluster_points_indices]
    for j, idx in enumerate(cluster_points_indices):
        plt.scatter(data_points[idx, 0], data_points[idx, 1], color=colors[i], marker=markers[i], s=100)
        plt.text(data_points[idx, 0] + 0.1, data_points[idx, 1] + 0.1, point_names[idx], fontsize=12)

plt.scatter(centroids[:, 0], centroids[:, 1], color='blue', marker='X', s=200, label='Centroids', edgecolor='black')

plt.title('K-Means Clustering of Data Points')
plt.xlabel('X-coordinate')
plt.ylabel('Y-coordinate')
plt.grid(True)
plt.legend(['Cluster 1 Points', 'Cluster 2 Points', 'Centroids'], loc='upper left')
plt.show()
