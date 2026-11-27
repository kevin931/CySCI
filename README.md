# CySCI
> Integrative single-cell analysis in Pythonm

## Installation

Currently, the package is available on GitHub (well, you are reading this: where else can this be?). Simply use the following command for installation:

```
pip install pip@git+https://github.com/kevin931/PyCytoData.git
```

### Dependencies and Packages

All dependencies should be taken care of by `pip`, but below are the packages that you need:

- `torch`
- `numpy`
- `scipy` 
- `annoy`
- `PyCytoData`

## Documentation and Examples

For all example, we expect the following:

1. All expression matrices are preprocessed and transform (e.g. Arcsinh for CyTOF data)
2. Expression matrices follow the tidy data format: Each row is a cell and each column is a channel (e.g. genes or proteins)
3. There exists a subset of channels that overlap between modalities.

### Data Loading

CySCI makes extensive usage of [`PyCytoData`](https://github.com/kevin931/PyCytoData), which handles IO and analysis of CyTOF data. CySCI extends it by allowing it to work with more single-cell-like data. Suppose your data is structured using csv:

```python

>>> from pycytodata import FileIO

>>> data1 = FileIO.load_expression(files="[path1]",
                                   col_names = True, delim = ",")
>>> data2 = FileIO.load_expression(files="[path2]",
                                   col_names = True, delim = ",")
```

`data1` and `data2` are both `PyCytoData` objects. Next, we will need to load cell types as the following. We assume that the cells are all ordered and there is an assigned label or unassigned label (e.g. `NA` or `unassigned`) for each: 

```python
>>> cell_types1 = FileIO.load_delim(files = "[path]")
>>> cell_types2 = FileIO.load_delim(files = "[path]")
```

Having everything loaded, we can construct our 

```python
>>> data1.cell_types = cell_types1
>>> data2.cell_types = cell_types2
```

### CySCI Object and Modeling Fitting

> [!NOTE]
> For the sake of demonstration, we assume that one modality is CyTOF and the other is scRNA-seq. Unassigned cells are called "unassigned".

Having loaded your data, we are going to construct a `PyCySCIData` object for modeling fittiing and training:


```python
>>> data = PyCySCIData(data1=data1,
                       data2=data2,
                       data1_name="CyTOF",
                       data2_name="scRNA", unassigned_cell_types="unassigned")
```
#### Train-Test Split

If desired, you can perform a train-test-split with the default being 70-15-15:

```python
>>> data.train_test_val_split()
```
If desired, you can split each modality differently under circumstances when differential throughput exists:

```python
>>> data = data.train_test_val_split_by_source("data1", train_pct=0.05, test_pct=0.9, valid_pct=0.05)
>>> data = data.train_test_val_split_by_source("data2", train_pct=0.8, test_pct=0.1, valid_pct=0.1)
```
Working with CyTOF data, the latter approach may be a good idea for improved efficiencyl.


#### Model Fitting

We can now proceed to fit the model:

```python
data = data.fit()
```
which implements the standard model with default parameters as introduced in the paper. You can tune the following parameters if you wish: `n_neighbors`, `reg_ca`, `max_epochs`, and `patience`. You can read the docstrings for detailed tuning guides.

#### Inference

After training the model, we need to perform inference by predicting cell types. We use Monte Carlo (MC) Dropout to estimate uncertainty and you have the option to 

```python
>>> results = data.transform(mc_dropout=100)
>>> results.save_results("[path_to_folder]")
```

The `results` object is another `PyCytoData` object, which will give you the option to run downstream DR using `CytofDR` if you wish.

The outputs from the `save_results` method include:

- The trained model
- A results `csv` with latent scores and predicted cell types
- A `csv` with loss function values 

All you need is to specify a directory.


## Publication and Reference

Our publication is forthcoming!


