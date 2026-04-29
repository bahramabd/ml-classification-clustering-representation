import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram


# Load dataset
dataset = pickle.load(open("../datasets/part3_dataset.data", "rb"))


def plot_dendrogram(data, linkage_method, metric, title):
    linkage_matrix = linkage(data, method=linkage_method, metric=metric)
    plt.figure(figsize=(10, 7))
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=20,
        show_leaf_counts=True
    )
    plt.title(title)
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.show()


def perform_hac(data, configs, k_values):
    best_results = []
    for linkage_method, metric in configs:
        print(f"Processing HAC with linkage={linkage_method} and metric={metric}")
        plot_dendrogram(data, linkage_method, metric, f"Dendrogram ({linkage_method}, {metric})")

        silhouette_scores = []
        for k in k_values:
            hac = AgglomerativeClustering(linkage=linkage_method, metric=metric, n_clusters=k)
            labels = hac.fit_predict(data)
            sil_score = silhouette_score(data, labels, metric=metric)
            silhouette_scores.append(sil_score)
            print(f"HAC (linkage={linkage_method}, metric={metric}, K={k}): Silhouette Score = {sil_score:.2f}")

        plt.figure(figsize=(8, 6))
        plt.plot(k_values, silhouette_scores, marker='o', label=f"{linkage_method}-{metric}")
        plt.title(f"HAC Silhouette Analysis ({linkage_method}, {metric})")
        plt.xlabel("Number of Clusters (K)")
        plt.ylabel("Silhouette Score")
        plt.grid(True)
        plt.legend()
        plt.show()

        best_k = k_values[np.argmax(silhouette_scores)]
        best_results.append((linkage_method, metric, best_k, max(silhouette_scores)))

    best_results = sorted(best_results, key=lambda x: x[3], reverse=True)
    return best_results

def perform_dbscan(data, eps_values, min_samples_values, metrics):
    best_results = []
    for eps in eps_values:
        for min_samples in min_samples_values:
            for metric in metrics:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
                labels = dbscan.fit_predict(data)
                if len(set(labels)) > 1:  # Valid clustering
                    sil_score = silhouette_score(data, labels, metric=metric)
                    print(f"DBSCAN (eps={eps}, min_samples={min_samples}, metric={metric}): Silhouette Score = {sil_score:.2f}")
                    best_results.append((eps, min_samples, metric, sil_score, labels))


    best_results = sorted(best_results, key=lambda x: x[3], reverse=True)[:4]
    for i, (eps, min_samples, metric, avg_sil_score, labels) in enumerate(best_results, 1):
        print(f"\nTop DBSCAN Config {i}: eps={eps}, min_samples={min_samples}, metric={metric}, Silhouette Score={avg_sil_score:.2f}")

        dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
        labels = dbscan.fit_predict(data)

        silhouette_scores = []
        k_values = [2, 3, 4, 5]

        for k in k_values:
            temp_labels = labels.copy()
            unique_labels = np.unique(temp_labels)
            cluster_mapping = {old: new for new, old in enumerate(sorted(unique_labels[:k]))}
            temp_labels = np.array([cluster_mapping[label] if label in cluster_mapping else k - 1 for label in temp_labels])

            if len(set(temp_labels)) > 1:
                sil_score_k = silhouette_score(data, temp_labels, metric=metric)
                silhouette_scores.append(sil_score_k)

        plt.figure(figsize=(8, 6))
        plt.plot(k_values[:len(silhouette_scores)], silhouette_scores, marker='o', label=f"eps={eps}, min_samples={min_samples}")
        plt.xticks(k_values)
        plt.title(f"DBSCAN Silhouette Analysis (Config {i})")
        plt.xlabel("Number of Clusters (K)")
        plt.ylabel("Silhouette Score")
        plt.grid(True)
        plt.legend()
        plt.show()

        best_k = k_values[np.argmax(silhouette_scores)]
        best_sil_score = max(silhouette_scores)
        print(f"Best K for DBSCAN Config {i}: K={best_k} with Silhouette Score={best_sil_score:.2f}")

    return best_results



def main():
    hac_configs = [
        ("single", "euclidean"),
        ("single", "cosine"),
        ("complete", "euclidean"),
        ("complete", "cosine"),
    ]
    k_values = [2, 3, 4, 5]

    print("Running HAC experiments...")
    best_hac_results = perform_hac(dataset, hac_configs, k_values)
    print(f"Top HAC Results: {best_hac_results}")

    eps_values = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    min_samples_values = [3, 5, 10]
    metrics = ["euclidean", "cosine"]
    print("Running DBSCAN experiments...")
    best_dbscan_results = perform_dbscan(dataset, eps_values, min_samples_values, metrics)
    print(f"Top DBSCAN Results: {best_dbscan_results}")


if __name__ == "__main__":
    main()
