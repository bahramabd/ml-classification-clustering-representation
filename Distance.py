import numpy as np
import math

class Distance:
    @staticmethod
    def calculateCosineDistance(x, y):
        dot_product = np.dot(x, y)
        norm_x = np.linalg.norm(x)
        norm_y = np.linalg.norm(y)
        if norm_x == 0 or norm_y == 0:
            return 0
        cosine_sim = dot_product / (norm_x * norm_y)
        cosine_dist = 1 - cosine_sim
        return cosine_dist

    @staticmethod
    def calculateMinkowskiDistance(x, y, p=2):
        diff = np.abs(np.array(x) - np.array(y))
        minkowski_dist = np.power(np.sum(np.power(diff, p)), 1/p)
        return minkowski_dist

    @staticmethod
    def calculateMahalanobisDistance(x, y, S_minus_1):
        diff = np.array(x) - np.array(y)
        mahalanobis_dist = math.sqrt(np.dot(np.dot(diff.T, S_minus_1), diff))
        return mahalanobis_dist
