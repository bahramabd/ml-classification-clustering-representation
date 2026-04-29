import pickle
import numpy as np
from sklearn.model_selection import StratifiedKFold
from Distance import Distance
from Part1.Knn import KNN


def cross_validation(dataset, labels, dist_functions, k_values, folds=10, repeats=5):
    results = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True)

    for dist_name, (similarity_function, similarity_params) in dist_functions.items():
        for k in k_values:
            accuracies = []
            for _ in range(repeats):
                fold_accuracies = []
                for train_idx, val_idx in skf.split(dataset, labels):
                    train_data, val_data = dataset[train_idx], dataset[val_idx]
                    train_labels, val_labels = labels[train_idx], labels[val_idx]

                    knn = KNN(train_data, train_labels, similarity_function, similarity_params, K=k)

                    correct = 0
                    for instance, label in zip(val_data, val_labels):
                        predicted_label = knn.predict(instance)
                        if predicted_label == label:
                            correct += 1

                    accuracy = correct / len(val_labels)
                    fold_accuracies.append(accuracy)

                accuracies.append(np.mean(fold_accuracies))

            avg_accuracy = np.mean(accuracies)
            conf_interval = (np.percentile(accuracies, 2.5), np.percentile(accuracies, 97.5))

            results.append({
                "K": k,
                "Distance": dist_name,
                "Avg Accuracy": avg_accuracy,
                "Confidence Interval": conf_interval
            })

    return results


dataset, labels = pickle.load(open("../datasets/part1_dataset.data", "rb"))

k_values = [1, 3, 5, 7, 9]
dist_functions = {
    "Minkowski (p=2)": (Distance.calculateMinkowskiDistance, [2]),
    "Minkowski (p=1)": (Distance.calculateMinkowskiDistance, [1]),
    "Cosine": (Distance.calculateCosineDistance, None),
    "Mahalanobis": (Distance.calculateMahalanobisDistance, [np.linalg.inv(np.cov(dataset, rowvar=False))])
}

res = cross_validation(dataset, labels, dist_functions, k_values)
res.sort(key=lambda x: x["Avg Accuracy"], reverse=True)
print("Hyperparameter Tuning Results:")
for result in res:
    print(f"K={result['K']}, Distance={result['Distance']}: "
          f"Avg Accuracy={result['Avg Accuracy']:.4f}, "
          f"Confidence Interval={result['Confidence Interval']}")
best_config = res[0]
print("\nBest Configuration:")
print(f"K={best_config['K']}, Distance={best_config['Distance']}: "
      f"Avg Accuracy={best_config['Avg Accuracy']:.4f}, "
      f"Confidence Interval={best_config['Confidence Interval']}")


