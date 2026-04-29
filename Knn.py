class KNN:
    def __init__(self, dataset, data_label, similarity_function, similarity_function_parameters=None, K=1):
        """
        :param dataset: 2D numpy array representing the dataset
        :param data_label: 1D numpy array containing labels for the dataset
        :param similarity_function: Function to compute similarity/distance
        :param similarity_function_parameters: Additional parameters for the similarity function
        :param K: Number of neighbors to consider
        """
        self.K = K
        self.dataset = dataset
        self.data_label = data_label
        self.similarity_function = similarity_function
        self.similarity_function_parameters = similarity_function_parameters

    def predict(self, instance):
        distances = []
        for i, point in enumerate(self.dataset):
            if self.similarity_function_parameters:
                distance = self.similarity_function(instance, point, *self.similarity_function_parameters)
            else:
                distance = self.similarity_function(instance, point)
            distances.append((distance, self.data_label[i]))
        distances.sort(key=lambda x: x[0])
        k_nearest_neighbors = distances[:self.K]

        labels = [label for _, label in k_nearest_neighbors]
        predicted_label = max(set(labels), key=labels.count)
        return predicted_label
