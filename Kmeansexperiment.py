import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load datasets
dataset1 = pickle.load(open("../datasets/part2_dataset_1.data", "rb"))
dataset2 = pickle.load(open("../datasets/part2_dataset_2.data", "rb"))


def perform_kmeans_analysis(dataset, dataset_name, max_k=10, repeats=10):
    k_values = list(range(2, max_k + 1))
    best_loss_scores = []
    avg_silhouette_scores = []
    loss_error_bars = []
    silhouette_error_bars = []

    for k in k_values:
        loss_results = []
        silhouette_results = []

        for _ in range(repeats):
            kmeans = KMeans(n_clusters=k, random_state=None, n_init=10, max_iter=300)
            labels = kmeans.fit_predict(dataset)
            loss_results.append(kmeans.inertia_)
            silhouette_results.append(silhouette_score(dataset, labels))

        best_loss = np.min(loss_results)
        avg_silhouette = np.mean(silhouette_results)
        loss_ci = 1.96 * (np.std(loss_results) / np.sqrt(repeats))
        silhouette_ci = 1.96 * (np.std(silhouette_results) / np.sqrt(repeats))

        loss_error_bars.append(loss_ci)
        silhouette_error_bars.append(silhouette_ci)

        best_loss_scores.append(best_loss)
        avg_silhouette_scores.append(avg_silhouette)
        print(f"K={k} -> Lowest loss: {best_loss:.4f}, Average Silhouette: {avg_silhouette:.4f}, "
              f"loss CI: ({best_loss - loss_ci:.4f}, {best_loss + loss_ci:.4f}), "
              f"Silhouette CI: ({avg_silhouette - silhouette_ci:.4f}, {avg_silhouette + silhouette_ci:.4f})")

    def compute_intvs(values, steps=5):
        min_val, max_val = min(values), max(values)
        rnd_min = int(min_val // 1000) * 1000
        rnd_max = int(np.ceil(max_val / 1000)) * 1000
        intv = (rnd_max - rnd_min) // steps
        return np.arange(rnd_min, rnd_max + intv, intv)

    def compute_silhouette_intvs(values, steps=5):
        min_val, max_val = min(values), max(values)
        rnd_min = np.floor(min_val * 10) / 10
        rnd_max = np.ceil(max_val * 10) / 10
        intv = (rnd_max - rnd_min) / steps
        return np.arange(rnd_min, rnd_max + intv, intv)

    loss_error_bars = np.array(loss_error_bars)
    silhouette_error_bars = np.array(silhouette_error_bars)

    plt.figure(figsize=(10, 5))
    plt.errorbar(k_values, best_loss_scores, yerr=loss_error_bars, fmt='-o', label="Lowest loss")
    plt.title(f"K-Means Elbow Method (Lowest loss) - {dataset_name}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("loss (Loss)")
    plt.xticks(k_values)
    plt.yticks(compute_intvs(best_loss_scores))
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.errorbar(k_values, avg_silhouette_scores, yerr=silhouette_error_bars, fmt='-o', label="Average Silhouette")
    plt.title(f"K-Means Elbow Method (Average Silhouette) - {dataset_name}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average Silhouette Score")
    plt.xticks(k_values)
    plt.yticks(compute_silhouette_intvs(avg_silhouette_scores))
    plt.legend()
    plt.grid(True)
    plt.show()


    return {
        "k_values": k_values,
        "best_loss_scores": best_loss_scores,
        "avg_silhouette_scores": avg_silhouette_scores,
        "loss_error_bars": loss_error_bars,
        "silhouette_error_bars": silhouette_error_bars
    }



results1 = perform_kmeans_analysis(dataset1, "Dataset 1")
results2 = perform_kmeans_analysis(dataset2, "Dataset 2")
