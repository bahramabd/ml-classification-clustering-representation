import pickle
import numpy as np
import torch
from sklearn.manifold import TSNE
from umap import UMAP
import matplotlib.pyplot as plt
from pca import PCA
from autoencoder import AutoEncoder

# The datasets are already preprocessed...
dataset1 = pickle.load(open("../datasets/part2_dataset_1.data", "rb"))
dataset2 = pickle.load(open("../datasets/part2_dataset_2.data", "rb"))


def apply_pca(data, projection_dim):
    pca = PCA(projection_dim=projection_dim)
    pca.fit(data)
    return pca.transform(data)


def apply_autoencoder(data, input_dim, projection_dim, learning_rate, iteration_count):
    autoencoder = AutoEncoder(input_dim, projection_dim, learning_rate, iteration_count)
    data_tensor = torch.tensor(data, dtype=torch.float32)
    autoencoder.fit(data_tensor)
    return autoencoder.transform(data_tensor).numpy()


def apply_tsne(data, projection_dim, perplexity=30, random_state=42):
    tsne = TSNE(n_components=projection_dim, random_state=random_state)
    return tsne.fit_transform(data)


def apply_umap(data, projection_dim, random_state=42):
    umap_model = UMAP(n_components=projection_dim, random_state=random_state, n_jobs=1)  # Explicitly set n_jobs=1
    return umap_model.fit_transform(data)


def plot_results(data, method_name, dataset_name):
    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], s=10, alpha=0.7)
    plt.title(f"{method_name} - {dataset_name}")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(True)
    plt.show()


def main():
    projection_dim = 2
    learning_rate = 0.001
    iteration_count = 100

    print("Processing Dataset 1...")
    print("Applying PCA...")
    pca_result1 = apply_pca(dataset1, projection_dim)
    plot_results(pca_result1, "PCA", "Dataset 1")

    print("Applying AutoEncoder...")
    autoencoder_result1 = apply_autoencoder(dataset1, dataset1.shape[1], projection_dim, learning_rate, iteration_count)
    plot_results(autoencoder_result1, "AutoEncoder", "Dataset 1")

    print("Applying t-SNE...")
    tsne_result1 = apply_tsne(dataset1, projection_dim)
    plot_results(tsne_result1, "t-SNE", "Dataset 1")

    print("Applying UMAP...")
    umap_result1 = apply_umap(dataset1, projection_dim)
    plot_results(umap_result1, "UMAP", "Dataset 1")

    print("Processing Dataset 2...")
    print("Applying PCA...")
    pca_result2 = apply_pca(dataset2, projection_dim)
    plot_results(pca_result2, "PCA", "Dataset 2")

    print("Applying AutoEncoder...")
    autoencoder_result2 = apply_autoencoder(dataset2, dataset2.shape[1], projection_dim, learning_rate, iteration_count)
    plot_results(autoencoder_result2, "AutoEncoder", "Dataset 2")

    print("Applying t-SNE...")
    tsne_result2 = apply_tsne(dataset2, projection_dim)
    plot_results(tsne_result2, "t-SNE", "Dataset 2")

    print("Applying UMAP...")
    umap_result2 = apply_umap(dataset2, projection_dim)
    plot_results(umap_result2, "UMAP", "Dataset 2")


if __name__ == "__main__":
    main()
