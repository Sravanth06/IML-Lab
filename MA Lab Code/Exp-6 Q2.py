import numpy as np
import matplotlib.pyplot as plt

data_points = np.array([
    [2], [4], [10], [12], [3], [20], [30], [11], [25]
])

k = 2

centroids = np.array([[2.0], [20.0]]) 

centroids_history = [centroids.copy()]

print("K-Means Clustering Iterations:")
print("-" * 40)
print(f"Initial Centroids: C1={centroids[0][0]}, C2={centroids[1][0]}\n")

max_iterations = 10 
for iteration in range(max_iterations):
    print(f"Iteration {iteration + 1}:")

    distances = np.array([np.abs(data_points - centroid) for centroid in centroids]).reshape(k, -1)
    cluster_assignments = np.argmin(distances, axis=0)

    print(f"  Data Point Assignments: {cluster_assignments} (0 for C1, 1 for C2)")

    new_centroids = np.array([
        data_points[cluster_assignments == i].mean(axis=0) if np.any(cluster_assignments == i) else centroids[i]
        for i in range(k)
    ])

    print(f"  New Centroids: C1={new_centroids[0][0]}, C2={new_centroids[1][0]}")

    if np.allclose(centroids, new_centroids):
        print("  Centroids converged. Stopping iterations.")
        break
    centroids = new_centroids
    centroids_history.append(centroids.copy())
    print("\n" + "-" * 40 + "\n")

print("\nFinal Clustering Result:")
print(f"Final Centroids: C1={centroids[0][0]}, C2={centroids[1][0]}")
print(f"Final Cluster Assignments: {cluster_assignments}")

plt.figure(figsize=(10, 4))
colors = ['r', 'g']
point_names = ['2', '4', '10', '12', '3', '20', '30', '11', '25']
y_jitter = np.random.normal(0, 0.05, len(data_points)) 

for i, (point, name) in enumerate(zip(data_points, point_names)):
    plt.scatter(point[0], y_jitter[i], color=colors[cluster_assignments[i]], s=100, zorder=2)
    plt.text(point[0] + 0.1, y_jitter[i] + 0.05, name, fontsize=9)

centroids_history = np.array(centroids_history)
for i in range(k):
    centroid_path_y = np.linspace(0, 0.2, len(centroids_history)) # Vary y-position for path clarity
    plt.plot(centroids_history[:, i, 0], centroid_path_y, color='blue', linestyle='--', marker='o', markersize=5, alpha=0.6, label=f'Centroid {i+1} Path' if i == 0 else "", zorder=1)
    for j, cent_pos in enumerate(centroids_history[:, i, 0]):
        plt.text(cent_pos, centroid_path_y[j] + 0.05, f'C{i+1} (Iter {j+1})', fontsize=8, color='blue', ha='center', va='bottom')

plt.scatter(centroids[:, 0], np.zeros(k) + 0.25, color='blue', marker='X', s=200, label='Final Centroids', edgecolor='black', zorder=3)
for i, cent in enumerate(centroids):
    plt.text(cent[0], 0.3, f'Final C{i+1}: {cent[0]:.2f}', fontsize=10, color='blue', ha='center')


plt.title('K-Means Clustering of 1D Data Points with Centroid Movement')
plt.xlabel('Data Value')
plt.ylabel('Cluster/Centroid Position (for visualization)')
plt.yticks([])
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()
