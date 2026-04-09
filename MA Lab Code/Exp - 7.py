# Agglomerative Clustering with Dendrogram

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Labels and data points
labels = ['A', 'B', 'C', 'D']
points = np.array([[1, 1], [2, 2], [4, 3], [5, 4]])

# Print data points
print("Data Points:")
for i, label in enumerate(labels):
    print(f"{label}: {points[i]}")

# Agglomerative Clustering model
model = AgglomerativeClustering(n_clusters=2, linkage='single')
model.fit(points)

# Cluster labels
cluster_labels = model.labels_
print("\nAgglomerative Clustering Result:")
print("Cluster Labels:", cluster_labels)

# Display clusters
for i in range(2):
    cluster_points = [labels[j] for j in range(len(labels)) if cluster_labels[j] == i]
    cluster_values = [points[j] for j in range(len(points)) if cluster_labels[j] == i]
    print(f"Cluster {i+1}: Points {cluster_points}, Values {cluster_values}")

# Create dendrogram
linked = linkage(points, method='single')

plt.figure(figsize=(6, 4))
dendrogram(linked, labels=labels)
plt.title("Dendrogram (Single Linkage)")
plt.xlabel("Points")
plt.ylabel("Distance")
plt.show()