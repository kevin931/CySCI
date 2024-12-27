import torch
import torch.nn as nn
from torch.optim.adam import Adam
import numpy as np

from CySCI.GAT import MultiSourcesGAT
from CySCI.graph import NNGraph
from PyCytoData import PyCytoData

from numpy.typing import NDArray, ArrayLike
from typing import Literal, Optional, Self


class PyCySCIData:
    
    def __init__(self, data1: PyCytoData, data2: PyCytoData, shared_channels: Optional[ArrayLike] = None, device: str|torch.device = "cpu"):
        
        self.data1: PyCytoData = data1
        self.data2: PyCytoData = data2
        self.device: str|torch.device = device
        
        # We need lineage channels
        if self.data1.lineage_channels is None:
            self.data1.lineage_channels = self.data1.channels
            
        if self.data2.lineage_channels is None:
            self.data2.lineage_channels = self.data2.channels
        
        # Shared Channels    
        self._shared_channels: NDArray
        
        if shared_channels is None:
            self._shared_channels = np.intersect1d(self.data1.lineage_channels, self.data2.lineage_channels)
        else:
            shared_channels = np.array(shared_channels)
            if not (np.all(shared_channels in self.data1.channels) and np.all(shared_channels in self.data2.channels)):
                raise ValueError("Some of the channels do not exist in either of the samples. Please check the `.lineage_channels` attributes for channel naming.")
            self._shared_channels = shared_channels
            
        if len(self.shared_channels) == 0:
            raise ValueError("Unable to find shared channels between `data1` and `data2`. Check the `.lineage_channels` attributes for channel naming.")
            
        # Source Indicators
        self.source: NDArray = np.concatenate([np.repeat(["1"], self.data1.n_cells),
                                               np.repeat("2", self.data2.n_cells)])
        
        # Cell Types
        self.cell_types: NDArray = np.concatenate([self.data1.cell_types, self.data2.cell_types])
        self.cell_types_id: dict = {}
        self.cell_types_int = torch.tensor(self._cell_types_to_int(), dtype=torch.long, device=self.device)
        self.n_cell_types: int = len(self.cell_types_id)
        
        # Attributes
        self._n_cells = self.data1.n_cells + self.data2.n_cells
        self._n_shared_channels = len(self.shared_channels)
        
        # Model
        self.device: str|torch.device = device
        self.graph: torch.Tensor
        self.mgat: MultiSourcesGAT
        self.loss_fn = nn.CrossEntropyLoss(reduction='mean')
        self.embeddings: torch.Tensor
        
        # Train Test Split
        self.train: torch.Tensor
        self.test: torch.Tensor
        self.valid: torch.Tensor
        
        self.train_labels: torch.Tensor
        self.val_labels: torch.Tensor
        self.test_labels: torch.Tensor
        
        # Metrics
        self.metrics: dict[str, Optional[float]] = {"Train Acc": None,
                                                    "Test Acc": None,
                                                    "Valid Acc": None}
        
        
    def train_test_val_split(self, train_pct: float, valid_pct: float, test_pct: float, stratified: bool = True):
        
        assert np.isclose(train_pct + valid_pct + test_pct, 1)
        
        indices = np.arange(self.n_cells)
        np.random.shuffle(indices)
        
        if stratified:
            cell_types = self.cell_types_int[indices]
            _, counts = np.unique(self.cell_types_int, return_counts=True)
            
            train_counts: NDArray = np.round(counts*train_pct).astype(int)
            test_counts: NDArray = np.round(counts*test_pct).astype(int)
            current_counts: NDArray = np.zeros((self.n_cell_types), dtype=np.int_)
            status: NDArray = np.empty((self.n_cells), dtype=np.int_)
            
            for i in range(self.n_cells):
                ct: int = int(cell_types[i])
                current_counts[ct] += 1
                
                if (current_counts[ct] <= train_counts[ct]):
                    status[i] = 0
                elif (current_counts[ct] <= train_counts[ct] + test_counts[ct]):
                    status[i] = 1
                else:
                    status[i] = 2
                    
            self.train = torch.tensor(indices[status == 0], device=self.device, dtype=torch.long)
            self.test = torch.tensor(indices[status == 1], device=self.device, dtype=torch.long)
            self.valid = torch.tensor(indices[status == 2], device=self.device, dtype=torch.long)
                
        else:
            self.train = torch.tensor(indices[:int(train_pct*len(indices))], device=self.device, dtype=torch.long)
            self.valid = torch.tensor(indices[int((train_pct + test_pct)*len(indices)):], device=self.device, dtype=torch.long)
            self.test = torch.tensor(indices[int(train_pct*len(indices)):int((train_pct + test_pct)*len(indices))], device=self.device, dtype=torch.long)
            
        self.train_labels = self.cell_types_int.index_select(0, self.train)
        self.val_labels = self.cell_types_int.index_select(0, self.valid)
        self.test_labels = self.cell_types_int.index_select(0, self.test)
        
        return self
        
        
    def train_CySCI(self,
                    n_neighbors: int,
                    metric: Literal['spearman', 'angular', 'euclidean', 'manhattan', 'hamming', 'dot'],
                    reg_param: float = 1.0,
                    max_epochs: int = 1000):
        
        # Tensor Prep
        self.graph = torch.tensor(NNGraph(data1 = self.data1,
                                          data2 = self.data2,
                                          shared_channels = self.shared_channels,
                                          n_neighbors = n_neighbors,
                                          metric = metric).fit_transform(), dtype=torch.long)
        
        data1 = torch.tensor(self.data1.expression_matrix, device=self.device, dtype=torch.float32)
        data2 = torch.tensor(self.data2.expression_matrix, device=self.device, dtype=torch.float32)

        # encoders
        layer_sizes_list = [[data1.shape[1], 64, 16],
                            [data2.shape[1], 64, 16]]
        self.mgat = MultiSourcesGAT(
            layer_sizes_list=layer_sizes_list,
            num_of_layers=2,
            num_heads_per_layer=[8, 1],
            num_features_per_layer=[16, 8, self.n_cell_types],
            add_skip_connection=True,
            dropout=0.6,
        ).to(self.device)

        optimizer = Adam(self.mgat.parameters(), lr=5e-3, weight_decay=5e-4)
        
        # Constants: Stopping criteria
        BEST_VAL_PERF, BEST_VAL_LOSS, PATIENCE_CNT = [0, 0, 0]

        # Start the training procedure
        for epoch in range(max_epochs):
            # Training loop
            scores_all = self.mgat(data1, data2, self.graph)[0]
            scores = scores_all.index_select(0, self.train)
            
            loss = self.loss_fn(scores, self.train_labels)
            # loss = classification_loss + reg_param * reg_loss
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Training Accuracy
            if epoch % 10 == 0:
                class_predictions = torch.argmax(scores, dim=-1)
                accuracy = torch.sum(torch.eq(class_predictions, self.train_labels).long()).item() / len(self.train_labels)
                print(f'GAT training: epoch={epoch + 1} | train acc={accuracy}')

            # Validation loop
            with torch.no_grad():
                
                scores_all = self.mgat(data1, data2, self.graph)[0]
                scores = scores_all.index_select(0, self.valid)
                
                loss = self.loss_fn(scores, self.val_labels)
                # loss = classification_loss + reg_param * reg_loss
                
                # Validation Accuracy
                class_predictions = torch.argmax(scores, dim=-1)
                accuracy = torch.sum(torch.eq(class_predictions, self.val_labels).long()).item() / len(self.val_labels)
                
                if epoch % 10 == 0:
                    print(f'GAT training: epoch={epoch + 1} | val acc={accuracy}')

                # The "patience" logic - should we break out from the training loop? If either validation acc keeps going up
                # or the val loss keeps going down we won't stop
                if accuracy > BEST_VAL_PERF or loss.item() < BEST_VAL_LOSS:
                    BEST_VAL_PERF = max(accuracy, BEST_VAL_PERF)  # keep track of the best validation accuracy so far
                    BEST_VAL_LOSS = min(loss.item(), BEST_VAL_LOSS)  # and the minimal loss
                    PATIENCE_CNT = 0  # reset the counter every time we encounter new best accuracy
                else:
                    PATIENCE_CNT += 1  # otherwise keep counting

                if PATIENCE_CNT >= 100:
                    break


        # torch.save({'state_dict': mgat.state_dict()},
        #            "out/oetjen/mgat_oetjen.pth")

        self.embeddings = self.mgat(data1, data2, self.graph)[0]
        return self
    
    
    def test_CySCI(self, verbose: bool = True):
        data1 = torch.tensor(self.data1.expression_matrix, device=self.device, dtype=torch.float32)
        data2 = torch.tensor(self.data2.expression_matrix, device=self.device, dtype=torch.float32)
        
        scores_all = self.mgat(data1, data2, self.graph)[0]
        scores = scores_all.index_select(0, self.test_labels)
        
        # Validation Accuracy
        class_predictions = torch.argmax(scores, dim=-1)
        accuracy = torch.sum(torch.eq(class_predictions, self.test_labels).long()).item() / len(self.test_labels)
        self.metrics["Test Acc"] = accuracy
        
        if verbose:
            print(f'GAT test set acc={accuracy}')
    
        return self
        

    @property 
    def shared_channels(self) -> NDArray:
        return self._shared_channels
    
    
    @property
    def n_cells(self) -> int:
        return self._n_cells
    
    
    @property
    def n_shared_channels(self) -> int:
        return self._n_shared_channels

    
    @shared_channels.setter
    def shared_channels(self, shared_channels):
        if not (np.all(shared_channels in self.data1.channels) and np.all(shared_channels in self.data2.channels)):
            raise ValueError("Some of the channels do not exist in either of the samples. Please check the `.lineage_channels` attributes for channel naming.")
        
        self._shared_channels = shared_channels
        
        
    def _cell_types_to_int(self) -> NDArray:
        """Map cell types to integers.

        This function maps cell types to integers for GAT training purposes.

        :return: An integer array representing all the cell types.
        :rtype: NDArray
        """
        unique_types = np.unique(self.cell_types)
        counter: int = 0
        for types in unique_types:
            self.cell_types_id[types] = counter
            counter +=1        
        return np.array([self.cell_types_id[x] for x in self.cell_types])

        
        

        







# def load_oetjen_data(n_neighbors=3):
#     oetjen_path = Path("./data/Oetjen")

#     subject_count = []
#     cytof_x_list = []
#     cytof_y_all = []
#     cytof_features = None
#     for cytof_path in sorted(oetjen_path.glob("cytof_*.txt")):
#         if "_types" in str(cytof_path):
#             continue
#         print(cytof_path)
#         cytof_df = pd.read_csv(cytof_path, index_col=None, sep='\t')
#         if cytof_features is None:
#             cytof_features = list(cytof_df.columns)
#         elif cytof_features != list(cytof_df.columns):
#             print(f"features do not match for {cytof_path.stem}")
#             exit()
#         cytof_x = cytof_df.values
#         cytof_x_list.append(cytof_x)
#         cytof_label_path = cytof_path.parent / f"{cytof_path.stem}_types.txt"
#         cytof_y = [label_to_int[line.strip()] for line in open(cytof_label_path).readlines()]
#         cytof_y_all += cytof_y
#         subject_count.append((cytof_path.stem, len(cytof_y)))
#     cytof_x_all = np.concatenate(cytof_x_list, axis=0)

#     common_scrna_feature_set = get_common_scrna_features(oetjen_path)
#     scrna_features = list(common_scrna_feature_set)

#     scrna_x_list = []
#     scrna_y_all = []
#     for scrna_path in sorted(oetjen_path.glob("scrna_*.txt")):
#         if "_types" in str(scrna_path):
#             continue
#         print(scrna_path)
#         scrna_df = pd.read_csv(scrna_path, index_col=None, sep='\t')
#         scrna_df = scrna_df.loc[:, scrna_features]
#         # if scrna_features is None:
#         #     scrna_features = list(scrna_df.columns)
#         # elif scrna_features != list(scrna_df.columns):
#         #     cur_scrna_features = list(scrna_df.columns)
#         #     print(set(scrna_features) - set(cur_scrna_features))
#         #     print(set(cur_scrna_features) - set(scrna_features))
#         #     print(f"features do not match for {scrna_path.stem}")
#         #     exit()
#         scrna_x = scrna_df.values
#         scrna_x_list.append(scrna_x)
#         scrna_label_path = scrna_path.parent / "scRNA_our_labels" / f"{scrna_path.stem}_types.txt"
#         scrna_y = [label_to_int[line.strip()] for line in open(scrna_label_path).readlines()]
#         scrna_y_all += scrna_y
#         subject_count.append((scrna_path.stem, len(scrna_y)))
#     scrna_x_all = np.concatenate(scrna_x_list, axis=0)

#     common_features = list(set(cytof_features) & set(scrna_features))
#     print(f"common feature count={len(common_features)} between cytof and scrna")
#     print(f"cytof feature count={len(cytof_features)}, total count={len(cytof_y_all)}")
#     print(f"scrna common feature count={len(scrna_features)}, total count={len(scrna_y_all)}")
#     cytof_c_index = [i for i, feature in enumerate(cytof_features) if feature in common_features]
#     cytof_c_x = cytof_x_all[:, cytof_c_index]
#     scrna_c_index = [i for i, feature in enumerate(scrna_features) if feature in common_features]
#     scrna_c_x = scrna_x_all[:, scrna_c_index]

#     print("build graph...")
#     cytof_dict = construct_graph_large_scale(cytof_x_all, cytof_x_all, n_neighbors=n_neighbors)
#     scrna_cytof_dict = construct_graph_large_scale(cytof_c_x, scrna_c_x, n_neighbors=n_neighbors)
#     cytof_scrna_dict = construct_graph_large_scale(scrna_c_x, cytof_c_x, n_neighbors=n_neighbors)
#     scrna_dict = construct_graph_large_scale(scrna_x_all, scrna_x_all, n_neighbors=n_neighbors)
#     print("done graph building.")

#     # concat order: cytof + scrna
#     n_cytof = cytof_x_all.shape[0]
#     n_scrna = scrna_x_all.shape[0]
#     source_indices = [0, n_cytof, n_cytof + n_scrna]
#     edge_dict = copy.deepcopy(cytof_dict)
#     for scrna_ind, cytof_indices in scrna_cytof_dict.items():
#         edge_dict[scrna_ind + n_cytof] = cytof_indices
#     for cytof_ind, scrna_indices in cytof_scrna_dict.items():
#         edge_dict[cytof_ind] = list(set([ind + n_cytof for ind in scrna_indices] + edge_dict[cytof_ind]))
#     for scrna_ind, scrna_indices in scrna_dict.items():
#         edge_dict[scrna_ind + n_cytof] = list(set([ind + n_cytof for ind in scrna_indices]
#                                                   + edge_dict[scrna_ind + n_cytof]))
#     node_labels = cytof_y_all + scrna_y_all
#     node_features_list = (cytof_x_all, scrna_x_all)
#     topology = build_edge_index(edge_dict, source_indices[-1])
#     return node_features_list, node_labels, topology, source_indices, subject_count


# def stratify_sampling_except_unassigned(node_labels, source_indices, train_ratio=0.2, val_ratio=0.2, random_state=1):
#     train_indices = []
#     val_indices = []
#     test_indices = []
#     for t in range(len(source_indices)-1):
#         s, e = source_indices[t], source_indices[t+1]
#         label_dist_se = dict()
#         for index in range(s, e):
#             label = node_labels[index]
#             if label not in label_dist_se:
#                 label_dist_se[label] = []
#             label_dist_se[label].append(index)

#         for label, indices in label_dist_se.items():
#             # exclude data of unassigned for training and validation
#             if label == 6:
#                 n_train = 0
#                 n_val = 0
#             else:
#                 num = len(indices)
#                 n_train = int(num * train_ratio)
#                 n_val = int(num * val_ratio)

#             r_indices = list(indices)
#             random.Random(random_state).shuffle(r_indices)
#             train_indices += r_indices[:n_train]
#             val_indices += r_indices[n_train:n_train+n_val]
#             test_indices += r_indices[n_train+n_val:]
#     return train_indices, val_indices, test_indices



# def get_main_loop(mgat: MultiSourcesGAT,
#                   data1: torch.Tensor,
#                   data2: torch.Tensor,
#                   cell_types: torch.Tensor,
#                   cross_entropy_loss: Callable,
#                   optimizer,
#                   graph: torch.Tensor,
#                   reg_param: float,
#                   train: torch.Tensor,
#                   validation: torch.Tensor,
#                   test: torch.Tensor,
#                   patience_period,
#                   time_start):

#     train_labels = cell_types.index_select(0, train)
#     val_labels = cell_types.index_select(0, validation)
#     test_labels = cell_types.index_select(0, test)

#     def get_node_indices(phase):
#         if phase == LoopPhase.TRAIN:
#             return train
#         elif phase == LoopPhase.VAL:
#             return validation
#         else:
#             return test

#     def get_node_labels(phase):
#         if phase == LoopPhase.TRAIN:
#             return train_labels
#         elif phase == LoopPhase.VAL:
#             return val_labels
#         else:
#             return test_labels

#     def main_loop(phase, epoch=0):
#         global BEST_VAL_PERF, BEST_VAL_LOSS, PATIENCE_CNT

#         # Certain modules behave differently depending on whether we're training the model or not.
#         # e.g. nn.Dropout - we only want to drop model weights during the training.
#         if phase == LoopPhase.TRAIN:
#             mgat.train()
#         else:
#             mgat.eval()

#         node_indices = get_node_indices(phase)
#         gt_node_labels = get_node_labels(phase)  # gt stands for ground truth
#         scores_all = mgat(data1, data2, graph)[0]
#         scores = scores_all.index_select(0, node_indices)

#         # TODO: Implement Regularization
#         # # compute cell abundance consistency between modalities within each subject
#         # probs = nn.functional.softmax(scores_all, dim=1)
#         # reg_loss = 0.0
#         # for subject, subject_ranges in data_subject_type_range.items():
#         #     cytof_range = subject_ranges["cytof"]
#         #     cytof_proportion_vector = torch.mean(probs[cytof_range[0]:cytof_range[1]], 0)
#         #     scrna_range = subject_ranges["scrna"]
#         #     scrna_proportion_vector = torch.mean(probs[scrna_range[0]:scrna_range[1]], 0)
#         #     reg_loss += torch.square(torch.dist(cytof_proportion_vector, scrna_proportion_vector, p=2))
#         # reg_loss /= len(data_subject_type_range)

#         loss = cross_entropy_loss(scores, gt_node_labels)
#         # loss = classification_loss + reg_param * reg_loss

#         if phase == LoopPhase.TRAIN:
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()

#         # Finds the index of maximum (unnormalized) score for every node and that's the class prediction for that node.
#         # Compare those to true (ground truth) labels and find the fraction of correct predictions -> accuracy metric.
#         class_predictions = torch.argmax(scores, dim=-1)
#         accuracy = torch.sum(torch.eq(class_predictions, gt_node_labels).long()).item() / len(gt_node_labels)

#         if phase == LoopPhase.TRAIN:
#             pass
#             # print(f'GAT training: time elapsed= {(time.time() - time_start):.2f} [s] | epoch={epoch + 1} | train acc={accuracy}')

#         elif phase == LoopPhase.VAL:
#             # Log to console
#             if epoch % 10 == 0:
#                 print(f'GAT training: time elapsed= {(time.time() - time_start):.2f} [s] | epoch={epoch + 1} | val acc={accuracy}')

#             # The "patience" logic - should we break out from the training loop? If either validation acc keeps going up
#             # or the val loss keeps going down we won't stop
#             if accuracy > BEST_VAL_PERF or loss.item() < BEST_VAL_LOSS:
#                 BEST_VAL_PERF = max(accuracy, BEST_VAL_PERF)  # keep track of the best validation accuracy so far
#                 BEST_VAL_LOSS = min(loss.item(), BEST_VAL_LOSS)  # and the minimal loss
#                 PATIENCE_CNT = 0  # reset the counter every time we encounter new best accuracy
#             else:
#                 PATIENCE_CNT += 1  # otherwise keep counting

#             if PATIENCE_CNT >= patience_period:
#                 raise Exception('Stopping the training, the universe has no more patience for this training.')

#         else:
#             return accuracy  # in the case of test phase we just report back the test accuracy

#     return main_loop  # return the decorated function


    
    

# def train_gat(reg_param=1.0):
#     global BEST_VAL_PERF, BEST_VAL_LOSS
#     #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     device = 'cpu'

#     n_neighbors = 3
#     node_features_list, node_labels, topology, source_indices, subject_count \
#         = load_oetjen_data(n_neighbors=n_neighbors)

#     # index subject to access cytof and scrna for its ranges in concatenated data.
#     total_count = 0
#     data_subject_type_range = dict()
#     for subject_name, count in subject_count:
#         data_type, subject_letter = subject_name.split("_")
#         if subject_letter not in data_subject_type_range:
#             data_subject_type_range[subject_letter] = dict()
#             if data_type not in data_subject_type_range[subject_letter]:
#                 data_subject_type_range[subject_letter][data_type] = dict()
#         data_subject_type_range[subject_letter][data_type] = (total_count, total_count + count)
#         total_count = total_count + count

#     # Indices that help us extract nodes that belong to the train/val and test splits
#     train_indices, val_indices, test_indices = stratify_sampling_except_unassigned(node_labels, source_indices)
#     train_indices = torch.tensor(train_indices, dtype=torch.long, device=device)
#     val_indices = torch.tensor(val_indices, dtype=torch.long, device=device)
#     test_indices = torch.tensor(test_indices, dtype=torch.long, device=device)

#     # Needs to be long int type (in implementation 3) because later functions like PyTorch's index_select expect it
#     edge_index = torch.tensor(topology, dtype=torch.long, device=device)
#     node_labels = torch.tensor(node_labels, dtype=torch.long, device=device)  # Cross entropy expects a long int
#     node_features_list = [torch.tensor(node_features, device=device, dtype=torch.float32) for node_features in node_features_list]

#     # encoders
#     layer_sizes_list = [[node_features_list[0].shape[1], 64, 16],
#                         [node_features_list[1].shape[1], 64, 16]]
#     mgat = MultiSourcesGAT(
#         layer_sizes_list=layer_sizes_list,
#         num_of_layers=2,
#         num_heads_per_layer=[8, 1],
#         num_features_per_layer=[16, 8, NUM_CLASSES],
#         add_skip_connection=True,
#         dropout=0.6,
#     ).to(device)

#     loss_fn = nn.CrossEntropyLoss(reduction='mean')
#     optimizer = Adam(mgat.parameters(), lr=5e-3, weight_decay=5e-4)

#     main_loop = get_main_loop(
#         mgat,
#         loss_fn,
#         optimizer,
#         node_features_list,
#         node_labels,
#         edge_index,
#         source_indices,
#         data_subject_type_range,
#         reg_param,
#         train_indices,
#         val_indices,
#         test_indices,
#         100,
#         time.time())

#     BEST_VAL_PERF, BEST_VAL_LOSS, PATIENCE_CNT = [0, 0, 0]  # reset vars used for early stopping

#     # Step 4: Start the training procedure
#     for epoch in range(1000):
#         # Training loop
#         main_loop(phase=LoopPhase.TRAIN, epoch=epoch)

#         # Validation loop
#         with torch.no_grad():
#             try:
#                 main_loop(phase=LoopPhase.VAL, epoch=epoch)
#             except Exception as e:  # "patience has run out" exception :O
#                 print(str(e))
#                 break  # break out from the training loop

#     # Step 5: Potentially test your model
#     # Don't overfit to the test dataset - only when you've fine-tuned your model on the validation dataset should you
#     # report your final loss and accuracy on the test dataset. Friends don't let friends overfit to the test data. <3

#     test_acc = main_loop(phase=LoopPhase.TEST)
#     print(f'Test accuracy = {test_acc}')

#     torch.save({'state_dict': mgat.state_dict()},
#                "out/oetjen/mgat_oetjen.pth")

#     graph_data = (node_features_list, edge_index)
#     embeddings = mgat(graph_data)[0]

#     pickle.dump((embeddings,
#                  node_labels,
#                  train_indices,
#                  val_indices,
#                  test_indices,
#                  source_indices,
#                  data_subject_type_range),
#                 open("out/oetjen/mgat_oetjen_out.pkl", "wb"))


# if __name__ == "__main__":
#     # load_oetjen_data()
#     # print(len(get_common_scrna_features(Path("Oetjen"))))
#     train_gat(reg_param=0)
