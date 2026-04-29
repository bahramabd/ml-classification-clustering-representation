import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# Load dataset
dataset = pickle.load(open("../datasets/part3_dataset.data", "rb"))


def apply_pca(data, n_components=2):
    pca = PCA(n_components=n_components)
    projected_data = pca.fit_transform(data)
    print(f"Explained Variance Ratio (PCA): {pca.explained_variance_ratio_}")
    return projected_data


def apply_tsne(data, perplexity=30, learning_rate=200, n_components=2, random_state=42):
    tsne = TSNE(n_components=n_components, perplexity=perplexity, learning_rate=learning_rate, random_state=random_state)
    return tsne.fit_transform(data)


def apply_umap(data, n_components=2, n_neighbors=15, min_dist=0.1, random_state=42):
    umap_model = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state)
    return umap_model.fit_transform(data)


def plot_results(data, method_name, config=None, labels=None):
    plt.figure(figsize=(8, 6))
    if labels is not None:
        plt.scatter(data[:, 0], data[:, 1], c=labels, s=10, cmap='viridis', alpha=0.7)
        plt.colorbar(label="Cluster Label")
    else:
        plt.scatter(data[:, 0], data[:, 1], s=10, alpha=0.7)
    plt.title(f"{method_name} Visualization" + (f" ({config})" if config else ""))
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True)
    plt.show()


def main():
    print("Applying PCA...")
    pca_result = apply_pca(dataset, n_components=2)
    plot_results(pca_result, "PCA")

    print("Applying t-SNE...")
    tsne_configs = [
        {"perplexity": 30, "learning_rate": 200},
        {"perplexity": 50, "learning_rate": 100},
        {"perplexity": 10, "learning_rate": 300},
    ]
    for config in tsne_configs:
        tsne_result = apply_tsne(dataset, **config)
        plot_results(tsne_result, "t-SNE", config)

    print("Applying UMAP...")
    umap_configs = [
        {"n_neighbors": 15, "min_dist": 0.1},
        {"n_neighbors": 50, "min_dist": 0.2},
        {"n_neighbors": 5, "min_dist": 0.05},
    ]
    for config in umap_configs:
        umap_result = apply_umap(dataset, **config)
        plot_results(umap_result, "UMAP", config)


if __name__ == "__main__":
    main()
