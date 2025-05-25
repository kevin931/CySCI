from annoy import AnnoyIndex
from scipy.stats import rankdata
from PyCytoData import PyCytoData
import numpy as np

from numpy.typing import NDArray
from typing import Literal


class NNGraph():
    
    def __init__(self,
                 data1: PyCytoData,
                 data2: PyCytoData,
                 shared_channels: NDArray,
                 n_neighbors: int = 5,
                 metric: Literal['spearman', 'angular', 'euclidean', 'manhattan', 'hamming', 'dot'] = "angular"):
        
        """A Nearest Neighborhood graph.
        """
        
        self.data1: PyCytoData = data1
        self.data2: PyCytoData = data2
        self.shared_channels: NDArray = shared_channels
        self.n_neighbors: int = n_neighbors
        self.metric: Literal['angular', 'euclidean', 'manhattan', 'hamming', 'dot'] = "angular" if metric == "spearman" else metric
        self.rank: bool = True if metric == "spearman" else False
    
    
    def _build_annoy(self,
                     source: PyCytoData,
                     query: PyCytoData,
                     metric: Literal['angular', 'euclidean', 'manhattan', 'hamming', 'dot']):

        ann: AnnoyIndex = AnnoyIndex(source.n_channels, metric = metric)
        
        i: int
        for i in range(source.n_cells):
            v = list(source.expression_matrix[i])
            ann.add_item(i, v)

        ann.build(10) # 10 trees
        
        graph: NDArray = np.empty((query.n_cells, self.n_neighbors))
        for i in range(query.n_cells):
            indices = ann.get_nns_by_vector(query.expression_matrix[i], self.n_neighbors + 1)
            graph[i] = indices[1:]
            
        return graph
    
    
    def _build_edge_index(self, graph, num_of_nodes, add_self_edges=True):
        """Build the edge index for GAT graphs.

        This function builds the edge index, which is used in GAT. This particular workflow
        is adapted from the Pytorch-GAT implementation (see MIT license below).

        :param graph: A KNN graph.
        :type graph: NDArray
        :param num_of_nodes: The number of total nodes (cells with combined modalities).
        :type num_of_nodes: NDArray
        :param add_self_edges: Add node itself with an edge, defaults to True
        :type add_self_edges: bool, optional
        :return: An edge index.
        :rtype: NDArray
        
        MIT License

        Copyright (c) 2020 Aleksa Gordić

        Permission is hereby granted, free of charge, to any person obtaining a copy
        of this software and associated documentation files (the "Software"), to deal
        in the Software without restriction, including without limitation the rights
        to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        copies of the Software, and to permit persons to whom the Software is
        furnished to do so, subject to the following conditions:

        The above copyright notice and this permission notice shall be included in all
        copies or substantial portions of the Software.

        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
        IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
        FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
        AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
        LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
        OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
        SOFTWARE.
        """
        
        source_nodes_ids, target_nodes_ids = [], []
        seen_edges = set()

        for src_node, neighboring_nodes in enumerate(graph):
            for trg_node in neighboring_nodes:
                # if this edge hasn't been seen so far we add it to the edge index (coalescing - removing duplicates)
                if (src_node, trg_node) not in seen_edges:  # it'd be easy to explicitly remove self-edges (Cora has none..)
                    source_nodes_ids.append(src_node)
                    target_nodes_ids.append(trg_node)

                    seen_edges.add((src_node, trg_node))

        if add_self_edges:
            source_nodes_ids.extend(np.arange(num_of_nodes))
            target_nodes_ids.extend(np.arange(num_of_nodes))

        # shape = (2, E), where E is the number of edges in the graph
        edge_index = np.row_stack((source_nodes_ids, target_nodes_ids))

        return edge_index


    def fit_transform(self, build_edge_index: bool = True):
        if self.rank:
            self.data1.expression_matrix = rankdata(self.data1.expression_matrix, axis = 1)
            self.data1.expression_matrix = self.data1.expression_matrix - np.mean(self.data1.expression_matrix, axis = 1).reshape(self.data1.n_cells, 1)
            self.data2.expression_matrix = rankdata(self.data2.expression_matrix, axis = 1)
            self.data2.expression_matrix = self.data2.expression_matrix - np.mean(self.data2.expression_matrix, axis = 1).reshape(self.data2.n_cells, 1)
        
        data1_shared = self.data1.subset(channels = self.shared_channels, in_place=False)
        data2_shared = self.data2.subset(channels = self.shared_channels, in_place=False)
        assert data1_shared is not None
        assert data2_shared is not None
        
        # Construct Graphs
        G1 = self._build_annoy(self.data1, self.data1, metric = self.metric)
        G2 = self._build_annoy(self.data2, self.data2, metric = self.metric)
        G2 += self.data1.n_cells
        G12 = self._build_annoy(data1_shared, data2_shared, metric = self.metric)
        G21 = self._build_annoy(data2_shared, data1_shared, metric = self.metric)
        G21 += self.data1.n_cells 
         
        graph = np.vstack((np.hstack((G1, G21)), np.hstack((G12, G2))))
        if build_edge_index:
            graph = self._build_edge_index(graph, self.data1.n_cells + self.data2.n_cells)
        
        return graph.astype(dtype = int)
        