import torch
import torch.nn as nn
from torch.optim.adam import Adam
import numpy as np
import pandas as pd

from CySCI.GAT import MultiSourcesGAT
from CySCI.graph import NNGraph
from PyCytoData import PyCytoData
from CytofDR.dr import Reductions

import os

from numpy.typing import NDArray, ArrayLike
from typing import Literal, Optional, Self, Callable


class PyCySCIResults(PyCytoData):
    
    def __init__(self,
                 expression_matrix: ArrayLike,
                 index: ArrayLike,
                 technology: ArrayLike,
                 train: ArrayLike,
                 valid: ArrayLike,
                 test: ArrayLike,
                 inference: ArrayLike,
                 predictions: ArrayLike,
                 mgat: MultiSourcesGAT|None = None,
                 loss: dict[str, dict]|None = None,
                 metrics: dict[str, list[float]]|None = None,
                 embedding: ArrayLike | None = None,
                 channels: ArrayLike | None = None,
                 cell_types: ArrayLike | None = None,
                 sample_index: ArrayLike | None = None):
        
        super().__init__(expression_matrix=expression_matrix,
                         channels=channels,
                         cell_types=cell_types,
                         sample_index=sample_index)
        
        if channels is None:
            self.channels = np.array(["Embedding" + str(i+1) for i in range(self.expression_matrix.shape[1])])
        
        self.index: NDArray = np.array(index)
        self.technology: NDArray = np.array(technology)
        self.train: NDArray = np.array(train)
        self.valid: NDArray = np.array(valid)
        self.test: NDArray = np.array(test)
        self.inference: NDArray = np.array(inference)
        self.predictions: NDArray = np.array(predictions)
        self.embedding: NDArray = np.array(embedding)
        self.loss: dict[str, dict]|None = loss
        self.metrics: dict[str, list[float]]|None = metrics
        self.mgat: MultiSourcesGAT|None = mgat
    
    
    def save_results(self, path: str):
        """Save the results of a CySCI run.

        This function saves the results of a CySCI run, including the train-test indices,
        predictions with cell type probabilities, low-dimensional embedding (if performed),
        as well as the loss function values. In the specified directory, it outputs two files:
        
        - `results.csv`: This file contains the predictions, embeddings, and other associated characteristics.
        - `loss.csv`: This file contains the loss function in each iteration.

        :param path: The directory in which all files should be save.
        :type path: str
        """
        
        if not os.path.isdir(path):
            os.makedirs(path)
        
        ## Save Results
        df: pd.DataFrame = pd.DataFrame({"Index": self.index,
                                         "Technology": self.technology,
                                         "Sample_Index": self.sample_index,
                                         "Cell_Types": self.cell_types,
                                         "Dataset": np.full(self.n_cells, "Train", dtype="object")})
        
        ## Save Results
        df.loc[self.test, "Dataset"] = "Test"
        df.loc[self.valid, "Dataset"]= "Valid"
        if len(self.inference) > 0:
            df.loc[self.inference, "Dataset"]= "Inference"
        
        # Original Embedding
        df[self.channels] = self.expression_matrix
        
        # Dimension Reduction
        if self.reductions is not None:
            for method in self.reductions.reductions.keys():
                channels = [method + str(i + 1) for i in range(2)]
                df[channels] = self.reductions.reductions[method]
                
        # Predictions
        df[["Predictions" + str(x+1) for x in range(len(self.predictions))]] = np.array(self.predictions).T
        
        df.to_csv(f"{path}/results.csv" , index = False)
        
        ## Save Model
        if self.mgat is not None:
            torch.save(self.mgat.state_dict(), f"{path}/model.pt")
        
        ## Save Loss Values
        if self.loss is not None and self.metrics is not None:
            df_loss: pd.DataFrame = pd.DataFrame({"Iter": np.arange(len(self.loss["Total"]["train"]))+1,
                                                "Total_train": self.loss["Total"]["train"],
                                                "Total_valid": self.loss["Total"]["valid"],
                                                "Classification_train": self.loss["Classification"]["train"],
                                                "Classification_valid": self.loss["Classification"]["valid"],
                                                "Regularization_train": self.loss["Regularization"]["train"],
                                                "Regularization_valid": self.loss["Regularization"]["valid"],
                                                "Acc_train": self.metrics["Train Acc"],
                                                "Acc_valid": self.metrics["Valid Acc"]})
            
            df_loss.to_csv(f"{path}/loss.csv" , index = False)
        
        
    @staticmethod
    def load_PyCySCIResults(path: str):
        df: pd.DataFrame = pd.read_csv(f"{path}/results.csv")
        
        data: PyCySCIResults = PyCySCIResults(expression_matrix=df.filter(regex="Embedding").to_numpy(),
                                              index = df["Index"].to_numpy(),
                                              technology=df["Technology"].to_numpy(),
                                              train = np.where(df["Dataset"] == "Train")[0],
                                              test = np.where(df["Dataset"] == "Test")[0],
                                              valid = np.where(df["Dataset"] == "Valid")[0],
                                              inference = np.where(df["Dataset"] == "Inference")[0],
                                              predictions = df.filter(regex="Predictions").to_numpy(),
                                              cell_types = df["Cell_Types"].to_numpy(),
                                              sample_index = df["Sample_Index"].to_numpy())
        
        if df.filter(regex="UMAP").shape[1] > 0:
            data.reductions = Reductions().add_reduction(df.filter(regex="UMAP").to_numpy(), "UMAP")
            
        return data
        
        
class PyCySCIData:
    
    def __init__(self,
                 data1: PyCytoData,
                 data2: PyCytoData,
                 data1_name: str|None = None,
                 data2_name: str|None = None,
                 shared_channels: Optional[ArrayLike] = None,
                 exclude_cell_types: Optional[ArrayLike] = None,
                 unassigned_cell_types: Optional[ArrayLike] = None,
                 device: str|torch.device = "cpu"):
        """A PyCySCIData class for running the CySCI model.

        This is the data and estimator class for running the CySCI model. The functionalities include
        data preprocessing (e.g. finding shared channels), train-test-validation split of datasets,
        and fitting the CySCI model using the Scikit-Learn interface. The trained model itself is stored
        within the object itself, and organized results are prepared in a `PyCySCIResults` object 
        returned with the `fit_transform()` and `transform()` methods.
        
        The design of the ``PyCySCIData`` class is similarly to that of ``PyCytoData``.

        :param data1: The first source of data as a `PyCytoData` object.
        :type data1: PyCytoData
        :param data2: The first source of data as a `PyCytoData` object. Both sources must share some common channel names.
        :type data2: PyCytoData
        :param shared_channels: Shared channel names, which can be manually specified here, defaults to None. If none
            is provided, the shared channels are automatically detected.
        :type shared_channels: Optional[ArrayLike], optional
        :param exclude_cell_types: Whether to exclude certain cell types (e.g. unassigned or unknown cells), defaults to None
        :type exclude_cell_types: Optional[ArrayLike], optional
        :param device: The device used or torch computation, defaults to "cpu". For a NVIDIA GPU machine, choose "cuda" if available.
        :type device: str | torch.device, optional
        :raises ValueError: 'data1' and 'data2' have no shared cell types.
        :raises ValueError: 'data1' and 'data2' have no shared cell types after excluding specified cell types.
        :raises ValueError: Some of the specified shared channels do not exist in either of the samples.
        :raises ValueError: Unable to find shared channels between `data1` and `data2`.
        """
        
        # Metadata and stuff
        self.data1: PyCytoData = data1
        self.data2: PyCytoData = data2        
        self.device: str|torch.device = device
        self.index: NDArray = np.concatenate((np.arange(data1.n_cells), np.arange(data2.n_cells) + data1.n_cells))
        
        # Finding shared cell types
        cell_types1: NDArray = np.unique(self.data1.cell_types)
        cell_types2: NDArray = np.unique(self.data2.cell_types)
        shared_cell_types: NDArray = np.intersect1d(cell_types1, cell_types2)
        
        if len(shared_cell_types) == 0:
            raise ValueError("'data1' and 'data2' have no shared cell types. Please check cell-type naming and assignment procedures.")
        
        # Excluding Specified Cell Types
        if exclude_cell_types is not None:
            shared_cell_types = shared_cell_types[np.isin(shared_cell_types, exclude_cell_types, invert=True)]
            if len(shared_cell_types) == 0:
                raise ValueError("'data1' and 'data2' have no shared cell types after excluding cell types in 'exclude_cell_types'.")
            
            temp_id1: NDArray = np.isin(self.data1.cell_types, shared_cell_types)
            temp_id2: NDArray = np.isin(self.data2.cell_types, shared_cell_types)
            self.data1 = self.data1[temp_id1]
            self.data2 = self.data2[temp_id2]
            self.index = self.index[np.concatenate((temp_id1, temp_id2))]
            
        # Technology Index
        if data1_name is None:
            data1_name = "data1"
        if data2_name is None:
            data2_name = "data2"    
        self.technology: NDArray = np.concatenate((np.repeat(data1_name, self.data1.n_cells),
                                                   np.repeat(data2_name, self.data2.n_cells)))
        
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
            if not (np.isin(shared_channels, self.data1.channels).all() and np.isin(shared_channels, self.data2.channels).all()):
                raise ValueError("Some of the channels do not exist in either of the samples. Please check the `.lineage_channels` attributes for channel naming.")
            self._shared_channels = shared_channels
            
        if len(self.shared_channels) == 0:
            raise ValueError("Unable to find shared channels between `data1` and `data2`. Check the `.lineage_channels` attributes for channel naming.")
            
        # Source Indicators
        self.source: NDArray = np.concatenate([np.repeat(["1"], self.data1.n_cells),
                                               np.repeat("2", self.data2.n_cells)])
        
        # Subjects
        self.subjects = np.unique(self.data1.sample_index)
        
        # Cell Types
        self.cell_types: NDArray = np.concatenate([self.data1.cell_types, self.data2.cell_types])
        self.cell_types_id: dict[str, int] = {}
        self.cell_types_int: torch.Tensor = torch.tensor(self._cell_types_to_int(), dtype=torch.long, device=self.device)
        self.cell_types_id_reverse: dict[int, str] = dict((v,k) for k,v in self.cell_types_id.items())
        self.n_cell_types: int = len(self.cell_types_id)
        self.unassigned_cell_types: NDArray|None = np.array(unassigned_cell_types) if unassigned_cell_types is not None else None
        if self.unassigned_cell_types is not None:
            self.n_cell_types -= len(np.unique(self.unassigned_cell_types))
        
        # Attributes
        self._n_cells = self.data1.n_cells + self.data2.n_cells
        self._n_shared_channels = len(self.shared_channels)
        
        # Model
        self.graph: torch.Tensor
        self.mgat: MultiSourcesGAT
        self.loss_fn_classification: Callable = nn.CrossEntropyLoss(reduction='mean')
        self.loss_fn_reconstruction: Callable = nn.MSELoss()
        self.embeddings: torch.Tensor
        
        # Train Test Split
        self.train: torch.Tensor
        self.test: torch.Tensor
        self.valid: torch.Tensor
        self.inference: torch.Tensor
        
        if self.unassigned_cell_types is not None:
            self.inference = torch.tensor(np.where(np.isin(self.cell_types, np.array(self.unassigned_cell_types)))[0], device=self.device, dtype = torch.long)
        else:
            self.inference = torch.tensor([], device=self.device)
        
        self.train_labels: torch.Tensor
        self.val_labels: torch.Tensor
        self.test_labels: torch.Tensor
        
        self._data1_train: torch.Tensor|None = None
        self._data1_test: torch.Tensor|None = None
        self._data1_valid: torch.Tensor|None = None
        self._data2_train: torch.Tensor|None = None
        self._data2_test: torch.Tensor|None = None
        self._data2_valid: torch.Tensor|None = None
        
        # Loss and metrics
        self.loss: dict[str, dict]        
        self.metrics: dict[str, list[float]]
        
        
    def train_test_val_split_by_source(self,
                                       source: Literal["data1", "data2"] = "data1",
                                       train_pct: float = 0.7,
                                       valid_pct: float = 0.15,
                                       test_pct: float = 0.15,
                                       stratify_by_types: bool = True):
        
        assert np.isclose(train_pct + valid_pct + test_pct, 1)
        
        if source not in ["data1", "data2"]:
            raise ValueError("The 'source' must be either 'data1' or 'data2'.")
        
        indices: NDArray
        if source == "data1":
            indices = np.arange(self.data1.n_cells)
        else: 
            indices = np.arange(self.data2.n_cells) + self.data1.n_cells
            
        cell_types = self.cell_types[indices]
        cell_types_int = self.cell_types_int[indices]
                
        if source == "data1":
            self._data1_train, self._data1_test, self._data1_valid = self._train_test_val_split(types = cell_types,
                                                                                                cell_types_int = cell_types_int,
                                                                                                train_pct = train_pct,
                                                                                                test_pct = test_pct,
                                                                                                stratify_by_types = stratify_by_types)
            
            if self._data2_train is not None:
                self.train = torch.cat((self._data1_train, self._data2_train))
                self.train_labels = self.cell_types_int.index_select(0, self.train)
        
            if self._data2_test is not None:
                self.test = torch.cat((self._data1_test, self._data2_test))
                self.test_labels = self.cell_types_int.index_select(0, self.test)
                
            if self._data2_valid is not None:
                self.valid = torch.cat((self._data1_valid, self._data2_valid))
                self.val_labels = self.cell_types_int.index_select(0, self.valid)
                
        else:
            self._data2_train, self._data2_test, self._data2_valid = self._train_test_val_split(types = cell_types,
                                                                                                cell_types_int = cell_types_int,
                                                                                                train_pct = train_pct,
                                                                                                test_pct = test_pct,
                                                                                                stratify_by_types = stratify_by_types)
            
            self._data2_train = self._data2_train + self.data1.n_cells
            self._data2_test = self._data2_test + self.data1.n_cells
            self._data2_valid = self._data2_valid + self.data1.n_cells
            
            if self._data1_train is not None:
                self.train = torch.cat((self._data1_train, self._data2_train))
                self.train_labels = self.cell_types_int.index_select(0, self.train)
                
            if self._data1_test is not None:
                self.test = torch.cat((self._data1_test, self._data2_test))
                self.test_labels = self.cell_types_int.index_select(0, self.test)
                
            if self._data1_valid is not None:
                self.valid = torch.cat((self._data1_valid, self._data2_valid))
                self.val_labels = self.cell_types_int.index_select(0, self.valid)

        return self   
    
    
    def _train_test_val_split(self,
                              types: NDArray,
                              cell_types_int: torch.Tensor,
                              train_pct: float = 0.7,
                              test_pct: float = 0.15,
                              stratify_by_types: bool = True):
        
        
        indices: NDArray = np.arange(types.shape[0])
        
        # Remove unassigned cell types
        if self.unassigned_cell_types is not None:
            unassigned_index = np.where(np.isin(types, np.array(self.unassigned_cell_types)))[0]
            indices = np.setdiff1d(indices, np.array(unassigned_index))
            
        np.random.shuffle(indices)
        
        if stratify_by_types:
            cell_types = cell_types_int[indices]
            _, counts = np.unique(cell_types_int[indices].cpu().numpy(), return_counts=True)
            
            train_counts: NDArray = np.round(counts*train_pct).astype(int)
            test_counts: NDArray = np.round(counts*test_pct).astype(int)
            current_counts: NDArray = np.zeros((self.n_cell_types), dtype=np.int_)
            status: NDArray = np.empty((len(indices)), dtype=np.int_)
            
            for i in range(len(indices)):
                ct: int = int(cell_types[i])
                current_counts[ct] += 1
                
                if (current_counts[ct] <= train_counts[ct]):
                    status[i] = 0
                elif (current_counts[ct] <= train_counts[ct] + test_counts[ct]):
                    status[i] = 1
                else:
                    status[i] = 2
                    
            train = torch.tensor(indices[status == 0], device=self.device, dtype=torch.long)
            valid = torch.tensor(indices[status == 2], device=self.device, dtype=torch.long)
            test = torch.tensor(indices[status == 1], device=self.device, dtype=torch.long)
            
        else:
            train = torch.tensor(indices[:int(train_pct*len(indices))], device=self.device, dtype=torch.long)
            valid = torch.tensor(indices[int((train_pct + test_pct)*len(indices)):], device=self.device, dtype=torch.long)
            test = torch.tensor(indices[int(train_pct*len(indices)):int((train_pct + test_pct)*len(indices))], device=self.device, dtype=torch.long)
        
        return train, test, valid
        
        
    def train_test_val_split(self,
                             train_pct: float = 0.7,
                             valid_pct: float = 0.15,
                             test_pct: float = 0.15,
                             stratify_by_types: bool = True) -> Self:
        """Split the data into training, validation, and testing subsets.

        This function automatically splits the dataset (both `data1` and `data2` together) into a training, validation,
        and testing sets according to the percentage given. By default, this procedure is stratified by the cell
        types given in `data1.cell_types` and `data2.cell_types`; if `stratified` is set to `False`, random sampling
        is performed.

        :param train_pct: The percentage of the training set, defaults to 0.7. All three percentages must add up to 1.
        :type train_pct: float
        :param valid_pct: The percentage of the testing set, defaults to 0.15. All three percentages must add up to 1.
        :type valid_pct: float
        :param test_pct: The percentage of the validation set, defaults to 0.15. All three percentages must add up to 1.
        :type test_pct: float
        :param stratified: Whether to perform stratified sampling by cell types, defaults to True
        :type stratified: bool, optional
        :param unassigned_index: The indicies for unassigned cells in the dataset, which will be used for inference.
        They are not included in the train-test-validation split. This enables to the training of cells on a small set of
        assigned cell and later predict the cell types of unassigned cells using CySCI. Only one of 'unassigned_index' or
        'unassigned_types' can be specified.
        :type unassigned_index: ArrayLike, optional
        :param unassigned_types: The cell-type names of the unassigned cells in the dataset. See details for this method
        ahove in the 'unassigned_index' section.
        :type unassigned_types: ArrayLike, optional
        :param unassigned_as_test: The cell-type names of the unassigned cells in the dataset. See details for this method
        ahove in the 'unassigned_index' section.
        :type unassigned_as_test: ArrayLike, optional
        :return: The `PyCySCIData` instance itself.
        :rtype: Self
        """
        
        assert np.isclose(train_pct + valid_pct + test_pct, 1)
        
        self.train, self.test, self.valid = self._train_test_val_split(types = self.cell_types,
                                                                       cell_types_int = self.cell_types_int,
                                                                       train_pct = train_pct,
                                                                       test_pct = test_pct,
                                                                       stratify_by_types = stratify_by_types)
            
        self.train_labels = self.cell_types_int.index_select(0, self.train)
        self.val_labels = self.cell_types_int.index_select(0, self.valid)
        self.test_labels = self.cell_types_int.index_select(0, self.test)
        
        return self
    
    
    def save_train_test_val(self, directory: str):
        """Save the train-test-split indices.

        This function allows the indices for train, test, valid, and inference indices of the
        input dataset. This allows reproducibility as well as testing parameters during
        multiple sessions without setting the same seed.

        :param directory: The directory in which the indices will be saved.
        :type directory: str
        """
        if not os.path.isdir(directory):
            os.makedirs(directory)
        
        np.savetxt(f"{directory}/train.txt", self.train.detach().cpu().numpy(), delimiter="\t", fmt = "%d")
        np.savetxt(f"{directory}/test.txt", self.test.detach().cpu().numpy(), delimiter="\t", fmt = "%d")
        np.savetxt(f"{directory}/valid.txt", self.valid.detach().cpu().numpy(), delimiter="\t", fmt = "%d")
        np.savetxt(f"{directory}/inference.txt", self.inference.detach().cpu().numpy(), delimiter="\t", fmt = "%d")
        
        return self
    
    
    def train_test_val_from_file(self, directory: str):
        """Load the train-test-val-split indices from pre-saved files.

        This function loads the indices for train, test, valid, and inference indices of the
        input dataset from previously saved files. The inputs are assumed to be saved using
        the `save_train_test_val` method in this class.

        :param directory: The directory in which the indices will be save.
        :type directory: str
        """
        self.train = torch.tensor(np.loadtxt(f"{directory}/train.txt", dtype = int, delimiter="\t"), device=self.device, dtype=torch.long)
        self.valid = torch.tensor(np.loadtxt(f"{directory}/valid.txt", dtype = int, delimiter="\t"), device=self.device, dtype=torch.long)
        self.test = torch.tensor(np.loadtxt(f"{directory}/test.txt", dtype = int, delimiter="\t"), device=self.device, dtype=torch.long)
        self.inference = torch.tensor(np.loadtxt(f"{directory}/inference.txt", dtype = int, delimiter="\t"), device=self.device, dtype=torch.long)
        
        self.train_labels = self.cell_types_int.index_select(0, self.train)
        self.val_labels = self.cell_types_int.index_select(0, self.valid)
        self.test_labels = self.cell_types_int.index_select(0, self.test)
        
        return self
        
        
    def _compute_loss(self,
                      scores,
                      outputs,
                      reg_ca: float,
                      reg_ca_dist: bool,
                      prior1: torch.Tensor,
                      prior2: torch.Tensor,
                      labels: torch.Tensor,
                      normalize: bool = False,
                      mode: Literal["train", "valid"] = "train"):
        loss = self.loss_fn_classification(scores, labels)
        if normalize:
            loss /= self._max_loss(loss, mode = mode)
        self.loss["Classification"][mode].append(loss.item())

        if reg_ca > 0:
            # Regularization: Cell proportions within each subject
            probs = nn.functional.softmax(outputs[0], dim=1)
            reg_loss = torch.tensor(0.0, device=self.device)
            for subject in self.subjects:
                index1, index2 = self.subject_indices[subject][mode]

                if len(index1) == 0 or len(index2) == 0:
                    continue

                if reg_ca_dist:
                    data1_proportion_vector = torch.mean(probs[index1], 0)
                    data2_proportion_vector = torch.mean(probs[index2], 0)
                else:
                    data1_proportion_vector = torch.zeros_like(probs[index1])
                    data1_proportion_vector[torch.arange(len(index1)), probs[index1].argmax(1)] = 1
                    data1_proportion_vector = data1_proportion_vector.sum(0) + prior1
                    data1_proportion_vector = data1_proportion_vector/torch.sum(data1_proportion_vector)
                    
                    data2_proportion_vector = torch.zeros_like(probs[index2])
                    data2_proportion_vector[torch.arange(len(index2)), probs[index2].argmax(1)] = 1
                    
                    # data2_proportion_vector[torch.arange(len(index2)), nn.functional.gumbel_softmax(probs[index2], hard = True)] = 1
                    data2_proportion_vector = data2_proportion_vector.sum(0) + prior2
                    data2_proportion_vector = data2_proportion_vector/torch.sum(data2_proportion_vector)
                reg_loss += torch.square(torch.dist(data1_proportion_vector, data2_proportion_vector, p=2))
            reg_loss /= len(self.subjects)
            if normalize:
                reg_loss /= self._max_loss(reg_loss, mode = mode, classification=False)
            self.loss["Regularization"][mode].append(reg_loss.item())
            
            loss += reg_ca * reg_loss
        else:
            self.loss["Regularization"][mode].append(0.0)
            
        self.loss["Total"][mode].append(loss.item())
            
        return loss
    
    
    def _max_loss(self,
                  current_loss: torch.Tensor,
                  mode: Literal["train", "valid"],
                  classification: bool = True) -> float:
        if classification:
            if current_loss > self.loss["Classification"]["max"] and mode == "train":
                self.loss["Classification"]["max"] = current_loss.item()
            return self.loss["Classification"]["max"]
        
        else:
            if current_loss > self.loss["Regularization"]["max"] and mode == "train":
                self.loss["Regularization"]["max"] = current_loss.item()
            return self.loss["Regularization"]["max"]
        
        
    def fit(self,
            n_neighbors: int,
            metric: Literal['spearman', 'angular', 'euclidean', 'manhattan', 'hamming', 'dot'],
            reg_ca: float = 1.0,
            reg_ca_dist: bool = True,
            prior1: ArrayLike|None = None,
            prior2: ArrayLike|None = None,
            normalize: bool = False,
            max_epochs: int = 1000,
            patience: int = 20) -> Self:
        """Fit the CySCI model.

        This method fits the full CySCI model from graph construction to model fitting.

        :param n_neighbors: Number of nearest neighbors used to construct the KNN graph.
        :type n_neighbors: int
        :param metric: Distance metric for the KNN graph. One of ``'spearman'``, ``'angular'``,
            ``'euclidean'``, ``'manhattan'``, ``'hamming'``, or ``'dot'``.
        :type metric: Literal
        :param reg_ca: Weight for the cell abundance regularization term, defaults to ``1.0``.
            Set to ``0`` to disable.
        :type reg_ca: float, optional
        :param reg_ca_dist: If ``True``, estimates cell-type proportions as the mean of softmax
            probabilities (soft assignment). If ``False`` (default), uses hard argmax one-hot
            encoding with a Dirichlet prior.
        :type reg_ca_dist: bool, optional
        :param prior1: [Deprecated] Dirichlet pseudocounts for ``data1`` cell-type proportions, of length
            ``n_cell_types``, defaults to ``None`` (all zeros). Only used when
            ``reg_ca_dist=False``. Can encode technology-specific expected abundances to
            prevent penalizing known systematic differences between sources.
        :type prior1: ArrayLike, optional
        :param prior2: [Deprecated] Dirichlet pseudocounts for ``data2`` cell-type proportions, of length
            ``n_cell_types``, defaults to ``None`` (all zeros). See ``prior1``.
        :type prior2: ArrayLike, optional
        :param normalize: Whether to normalize each loss component by its running maximum during
            training to keep components on a comparable scale, defaults to ``True``.
        :type normalize: bool, optional
        :param max_epochs: Maximum number of training epochs, defaults to ``1000``.
        :type max_epochs: int, optional
        :param patience: Number of consecutive epochs without improvement in validation accuracy
            or validation loss before early stopping, defaults to ``20``.
        :type patience: int, optional
        :return: The ``PyCySCIData`` instance itself.
        :rtype: Self
        """
        # Tensor Prep
        self.graph = torch.tensor(NNGraph(data1 = self.data1,
                                          data2 = self.data2,
                                          shared_channels = self.shared_channels,
                                          n_neighbors = n_neighbors,
                                          metric = metric).fit_transform(),
                                  dtype=torch.long, device=self.device)
        
        data1 = torch.tensor(self.data1.expression_matrix, device=self.device, dtype=torch.float32)
        data2 = torch.tensor(self.data2.expression_matrix, device=self.device, dtype=torch.float32)
        
        if prior1 is None:
            prior1 = np.repeat(0.0, self.n_cell_types)
        if prior2 is None:
            prior2 = np.repeat(0.0, self.n_cell_types)
            
        prior1 = torch.tensor(prior1, device=self.device, dtype=torch.float32)
        prior2 = torch.tensor(prior2, device=self.device, dtype=torch.float32)

        # encoders
        layer_sizes_list = [[data1.shape[1], 64, 16],
                            [data2.shape[1], 64, 16]]
        self.mgat = MultiSourcesGAT(
            layer_sizes_list=layer_sizes_list,
            num_of_layers=2,
            num_heads_per_layer=[8, 1],
            num_features_per_layer=[16, 8, self.n_cell_types],
            ae_input_dim=self.n_cell_types,
            add_skip_connection=True,
            dropout=0.6,
        ).to(self.device)

        optimizer = Adam(self.mgat.parameters(), lr=5e-3, weight_decay=5e-4)
        
        # Constants: Stopping criteria
        BEST_VAL_PERF, BEST_VAL_LOSS, PATIENCE_CNT = [0, float("inf"), 0]
        
        self.loss = {"Total": {"train": [], "valid": []}, 
                     "Classification": {"train": [], "valid": [], "max": 0.0},
                     "Regularization": {"train": [], "valid": [], "max": 0.0}}
        self.metrics = {"Train Acc": [],
                        "Valid Acc": []}

        # Precompute subject indices as GPU tensors to avoid repeated numpy ops each epoch
        self.subject_indices = {}
        for subject in self.subjects:
            idx1 = torch.tensor(np.where(self.data1.sample_index == subject)[0],
                                device=self.device, dtype=torch.long)
            idx2 = torch.tensor(np.where(self.data2.sample_index == subject)[0] + self.data1.n_cells,
                                device=self.device, dtype=torch.long)
            self.subject_indices[subject] = {
                "train": (idx1[torch.isin(idx1, self.train)], idx2[torch.isin(idx2, self.train)]),
                "valid": (idx1[torch.isin(idx1, self.valid)], idx2[torch.isin(idx2, self.valid)])
            }

        # Start the training procedure
        for epoch in range(max_epochs):
            # Training loop
            outputs = self.mgat(data1, data2, self.graph)
            scores = outputs[0].index_select(0, self.train)
            loss = self._compute_loss(scores = scores, outputs = outputs,
                                      reg_ca = reg_ca, reg_ca_dist = reg_ca_dist, prior1 = prior1,
                                      prior2 = prior2, labels = self.train_labels, normalize = normalize,
                                      mode = "train")
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Training Accuracy
            class_predictions = torch.argmax(scores, dim=-1)
            accuracy = torch.sum(torch.eq(class_predictions, self.train_labels).long()).item() / len(self.train_labels)
            self.metrics["Train Acc"].append(accuracy)
            if epoch % 10 == 0:
                print((f'GAT training: epoch={epoch + 1} | Train acc={np.round(accuracy, 5)} | '
                       f'Classification loss={np.round(self.loss["Classification"]["train"][epoch], 5)} | '
                       f'Reg loss={np.round(self.loss["Regularization"]["train"][epoch], 5) if reg_ca > 0 else "NA"}'
                       ))

            # Validation loop
            with torch.no_grad():
                
                outputs = self.mgat(data1, data2, self.graph)
                scores = outputs[0].index_select(0, self.valid)
                loss = self._compute_loss(scores = scores, outputs = outputs,
                                          reg_ca = reg_ca, reg_ca_dist = reg_ca_dist, prior1 = prior1,
                                          prior2 = prior2, labels = self.val_labels, normalize = normalize,
                                          mode = "valid")

                # Validation Accuracy
                class_predictions = torch.argmax(scores, dim=-1)
                accuracy = torch.sum(torch.eq(class_predictions, self.val_labels).long()).item() / len(self.val_labels)
                self.metrics["Valid Acc"].append(accuracy)
                
                if epoch % 10 == 0:
                    print((f'GAT training: epoch={epoch + 1} | Val acc={np.round(accuracy, 5)} | '
                           f'Classification loss={np.round(self.loss["Classification"]["valid"][epoch], 5)} | '
                           f'Reg loss={np.round(self.loss["Regularization"]["valid"][epoch], 5) if reg_ca > 0 else "NA"}'
                           ))

                # The "patience" logic - should we break out from the training loop? If either validation acc keeps going up
                # or the val loss keeps going down we won't stop
                if accuracy > BEST_VAL_PERF or loss.item() < BEST_VAL_LOSS:
                    BEST_VAL_PERF = max(accuracy, BEST_VAL_PERF)  # keep track of the best validation accuracy so far
                    BEST_VAL_LOSS = min(loss.item(), BEST_VAL_LOSS)  # and the minimal loss
                    PATIENCE_CNT = 0  # reset the counter every time we encounter new best accuracy
                else:
                    PATIENCE_CNT += 1  # otherwise keep counting

                if PATIENCE_CNT >= patience:
                    break

        return self
    
    
    def fit_transform(self,
                      n_neighbors: int,
                      metric: Literal['spearman', 'angular', 'euclidean', 'manhattan', 'hamming', 'dot'],
                      reg_ca: float = 1.0,
                      reg_ca_dist: bool = True,
                      prior1: ArrayLike|None = None,
                      prior2: ArrayLike|None = None,
                      normalize: bool = False,
                      max_epochs: int = 1000,
                      patience: int = 20,
                      mc_dropout: int = 0) -> PyCySCIResults:
        
        """Fit the CySCI model and perform inference.

        This method fits the full CySCI model from graph construction to model fitting. It then performs
        inferenced by calling the ``.transform()`` method with ``mc_dropout``.

        :param n_neighbors: Number of nearest neighbors used to construct the KNN graph.
        :type n_neighbors: int
        :param metric: Distance metric for the KNN graph. One of ``'spearman'``, ``'angular'``,
            ``'euclidean'``, ``'manhattan'``, ``'hamming'``, or ``'dot'``.
        :type metric: Literal
        :param reg_ca: Weight for the cell abundance regularization term, defaults to ``1.0``.
            Set to ``0`` to disable.
        :type reg_ca: float, optional
        :param reg_ca_dist: If ``True``, estimates cell-type proportions as the mean of softmax
            probabilities (soft assignment). If ``False`` (default), uses hard argmax one-hot
            encoding with a Dirichlet prior.
        :type reg_ca_dist: bool, optional
        :param prior1: [Deprecated] Dirichlet pseudocounts for ``data1`` cell-type proportions, of length
            ``n_cell_types``, defaults to ``None`` (all zeros). Only used when
            ``reg_ca_dist=False``. Can encode technology-specific expected abundances to
            prevent penalizing known systematic differences between sources.
        :type prior1: ArrayLike, optional
        :param prior2: [Deprecated] Dirichlet pseudocounts for ``data2`` cell-type proportions, of length
            ``n_cell_types``, defaults to ``None`` (all zeros). See ``prior1``.
        :type prior2: ArrayLike, optional
        :param normalize: Whether to normalize each loss component by its running maximum during
            training to keep components on a comparable scale, defaults to ``True``.
        :type normalize: bool, optional
        :param max_epochs: Maximum number of training epochs, defaults to ``1000``.
        :type max_epochs: int, optional
        :param patience: Number of consecutive epochs without improvement in validation accuracy
            or validation loss before early stopping, defaults to ``20``.
        :type patience: int, optional
        :param mc_dropout: Number of Monte Carlo Dropout (MC Dropout) iteration to run, defaults to ``20``.
        :type mc_dropout: int, optional
        :return: A ``PyCySCIResults`` object.
        :rtype: PyCySCIResults
        """

        self.fit(n_neighbors=n_neighbors,
                 metric=metric,
                 reg_ca=reg_ca,
                 reg_ca_dist=reg_ca_dist,
                 prior1=prior1,
                 prior2=prior2,
                 normalize=normalize,
                 max_epochs=max_epochs,
                 patience=patience)

        return self.transform(mc_dropout=mc_dropout)
        
    
    def transform(self, mc_dropout: int = 0) -> PyCySCIResults:
        data1: torch.Tensor = torch.tensor(self.data1.expression_matrix, device=self.device, dtype=torch.float32)
        data2: torch.Tensor = torch.tensor(self.data2.expression_matrix, device=self.device, dtype=torch.float32)
        
        output: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        self.mgat.eval()
        predictions: list[list[str]] = []
        
        # Predictions
        with torch.no_grad():
            if mc_dropout > 1:
                for m in self.mgat.modules():
                    if m.__class__.__name__ == "Dropout":
                        m.train()
                
                output = self.mgat(data1, data2, self.graph)
                scores_all: torch.Tensor = torch.argmax(output[0], dim=-1)
                predictions.append([self.cell_types_id_reverse[int(x)] for x in scores_all])
                
                for i in range(mc_dropout-1):
                    temp = self.mgat(data1, data2, self.graph)
                    scores_all: torch.Tensor = torch.argmax(temp[0], dim=-1)
                    predictions.append([self.cell_types_id_reverse[int(x)] for x in scores_all])
                        
            else:
                output = self.mgat(data1, data2, self.graph)
                scores_all: torch.Tensor = torch.argmax(output[0], dim=-1)
                predictions.append([self.cell_types_id_reverse[int(x)] for x in scores_all])
                
        results = PyCySCIResults(output[0].detach().cpu().numpy(),
                                 index = self.index,
                                 train = self.train.detach().cpu().numpy(),
                                 test = self.test.detach().cpu().numpy(),
                                 valid = self.valid.detach().cpu().numpy(),
                                 inference = self.inference.detach().cpu().numpy(),
                                 technology = self.technology,
                                 predictions = predictions,
                                 mgat = self.mgat,
                                 loss = self.loss,
                                 metrics = self.metrics,
                                 cell_types = np.concatenate((self.data1.cell_types, self.data2.cell_types)),
                                 sample_index = np.concatenate((self.data1.sample_index, self.data2.sample_index))
                                 )
    
        return results
        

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
        if not (np.isin(shared_channels, self.data1.channels).all() and np.isin(shared_channels, self.data2.channels).all()):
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
