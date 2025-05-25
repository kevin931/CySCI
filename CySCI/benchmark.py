import CytofDR
from CySCI.graph import NNGraph
from PyCytoData import PyCytoData

import numpy as np

from numpy.typing import NDArray


def evaluate_dr(data1: PyCytoData, data2: PyCytoData, dr: NDArray, dr_name: str, cell_types: NDArray):
    
    # Original space data
    if data1.lineage_channels is None:
        data1.lineage_channels = data1.channels
            
    if data2.lineage_channels is None:
        data2.lineage_channels = data2.channels
    
    shared_channels = np.intersect1d(data1.lineage_channels, data2.lineage_channels)
    data_neighbors = NNGraph(data1, data2, shared_channels).fit_transform(build_edge_index=False)
    
    # Embedding Data
    embedding1 = PyCytoData(dr[:data1.n_cells], channels = ["UMAP1", "UMAP2"])
    embedding2 = PyCytoData(dr[data1.n_cells:], channels = ["UMAP1", "UMAP2"])
    embedding_neighbors = NNGraph(embedding1, embedding2, np.array(["UMAP1", "UMAP2"])).fit_transform(build_edge_index=False)
    
    # Benchmark
    results: dict[str, list] = {"DR": [dr_name]*6,
                                "Metric": ["KNN", "NPE", "CHI", "SIL", "DBI", "RF"],
                                "Value": []}
    
    results["Value"].append(CytofDR.evaluation.EvaluationMetrics.KNN(data_neighbors, embedding_neighbors))
    results["Value"].append(CytofDR.evaluation.EvaluationMetrics.NPE(data_neighbors, embedding_neighbors, cell_types))
    results["Value"].append(CytofDR.evaluation.EvaluationMetrics.calinski_harabasz(dr, cell_types))
    results["Value"].append(CytofDR.evaluation.EvaluationMetrics.silhouette(dr, cell_types))
    results["Value"].append(CytofDR.evaluation.EvaluationMetrics.davies_bouldin(dr, cell_types))
    results["Value"].append(CytofDR.evaluation.EvaluationMetrics.random_forest(dr, cell_types))
    
    return results


# class MultiSourcePCD():
#     """Point Cluster Distance
    
#     This class is used to compute the Point Cluster Distance. Instead of full pairwise
#     distance, this distance metric computes the distance between each cluster centroid
#     and all other point. The memory complexity is N_cluster*N instead of (N^2)/2.
    
#     :param X: The input data array.
#     :param labels: Labels for the data array.
#     :param dist_metric: The distance metric to use. This supports "euclidean", "manhattan", or "cosine", defaults to "euclidean"
        
#     :Attributes:
#         - **X**: The input data array.
#         - **labels**: Labels for the data array.
#         - **dist_metric**: The distance metric to use. This supports "euclidean", "manhattan", or "cosine", defaults to "euclidean"
#         - **dist**: The calculated distance array. The first axis corresponds to each observation in the original array and the second axis is all the cluster centroids, optional.
#     """
    
#     def __init__(self, data1: NDArray, data2, labels: NDArray, dist_metric: str="euclidean"):
#         self.data1: NDArray = data1
#         self.data2: NDArray = data2
#         self.labels: NDArray = labels
#         self.dist_metric = dist_metric.lower()
#         self.dist: Optional[NDArray] = None
#         self.index: Optional[NDArray] = None
        
        
#     def fit(self, flatten: bool=False) -> NDArray:
#         """Fit the distance metric.

#         This method calculates the distance metric based on the class attributes.
        
#         :param flatten: Whether to flatten the return into a 1-d vector

#         :return: The calculate distance array.
#         """
#         index: NDArray
#         inverse: NDArray
#         index, inverse = np.unique(self.labels, return_inverse=True)
        
#         self.dist = np.empty((self.X.shape[0], index.size))
#         self.index = index
#         centroid: NDArray = self._cluster_centroid(self.X, index, inverse)
#         dist = self._distance_func(dist_metric=self.dist_metric)
        
#         i: int
#         obs: NDArray
#         for i, obs in enumerate(self.X):
#             self.dist[i] = dist(obs, centroid)
            
#         if flatten:
#             return self.flatten(self.dist)
#         else:
#             return self.dist
        
    
#     @staticmethod
#     def flatten(dist: NDArray) -> np.ndarray:
#         """Flatten an array

#         This method is a wrapper for the ``flatten`` method in ``numpy``.

#         :param dist: The distance array.

#         :return: The flattened array.
#         """
#         return dist.flatten()
    
    
#     @staticmethod
#     def _distance_func(dist_metric: str="euclidean") -> Callable[[np.ndarray, np.ndarray], float]:
#         if dist_metric == "manhattan":
#             return MultiSourcePCD._manhattan
#         elif dist_metric == "cosine":
#             return PointClusterDistance._cosine
#         else:    
#             return MultiSourcePCD._euclidean
    
    
#     @staticmethod
#     def _euclidean(X1: np.ndarray, X2: np.ndarray) -> float:
#         """Euclidean distance

#         This is an implementation of the Euclidean distance.

#         Args:
#         :param X1: The array to calculate Euclidean distance.
#         :param X2: The array to calculate Euclidean distance.

#         :return: The euclidean distance
#         """
#         return np.sqrt(np.sum(np.square(X1-X2), axis=1))
    
    
#     @staticmethod
#     def _manhattan(X1: np.ndarray, X2: np.ndarray) -> float:
#         """Euclidean distance

#         This is an implementation of the Manhattan distance.

#         Args:
#         :param X1: The array to calculate Manhattan distance.
#         :param X2: The array to calculate Manhattan distance.

#         :return: The Manhattan distance
#         """
#         return np.sum(np.abs(X1-X2), axis=1)
    
    
#     @staticmethod
#     def _cosine(X1: np.ndarray, X2: np.ndarray) -> float:
#         """Cosine distance

#         This is an implementation of the Cosine distance.

#         Args:
#         :param X1: The array to calculate Cosine distance.
#         :param X2: The array to calculate Cosine distance.

#         :return: The Cosine distance
#         """
#         return np.sum(X1*X2, axis=1)/(np.sqrt(np.sum(X1**2))*np.sqrt(np.sum(X2**2, axis=1)))
    
    
#     @staticmethod
#     def _cluster_centroid(X: np.ndarray, index: np.ndarray, inverse: np.ndarray) -> np.ndarray:
#         """Find the centroids of clustered data.

#         With the input array and labels, this method computes all centroids using
#         the labels as clusters.

#         :param X: The original data array.
#         :param index: The unique IDs of the observations.
#         :param inverse: The indicies to reconstruct the original array.

#         :return: The cluster centroids.
#         """
#         centroid: NDArray = np.empty((index.size, X.shape[1]))
#         for i in range(len(index)):
#             centroid[i] = np.mean(X[inverse==i])
            
#         return centroid
