from PyCytoData import PyCytoData
import numpy as np
import pandas as pd
import re

from numpy.typing import NDArray

def read_PyCytoData(path: str) -> PyCytoData:
    
    df = pd.read_csv(path)
    instrument_channels: list[str] = []
    instrument_channel_names: list[str] = []
    lineage_channels: list[str] = []
    lineage_channel_names: list[str] = []

    co: str    
    for co in df.columns:
        names_lineage: list[str] = re.split("^Lineage_", co)
        names_instrument: list[str] = re.split("=^Instrument_", co)
        
        if len(names_lineage) == 2:
            lineage_channels.append(co)
            lineage_channel_names.append(names_lineage[1])
            
        if len(names_instrument) == 2:
            instrument_channels.append(co)
            instrument_channel_names.append(names_lineage[1])
            
    data: PyCytoData = PyCytoData(expression_matrix=df[instrument_channels + lineage_channels],
                                  channels = instrument_channel_names + lineage_channel_names,
                                  lineage_channels=lineage_channel_names,
                                  cell_types = df["Cell_Types"],
                                  sample_index = df["Sample_Index"])
    
    return data

    

def write_PyCytoData(data: PyCytoData, path: str):
    
    df = pd.DataFrame({"Sample_Index": data.sample_index, 
                       "Cell_Types": data.cell_types})
    
    # Lineage Channels
    channels: NDArray = data.channels[data._lineage_channels_indices]
    channels = np.char.add(np.array("Lineage_"), channels)
    df[channels] = data.expression_matrix[:,data._lineage_channels_indices]
    
    if len(data.channels) > len(channels):
        assert data.lineage_channels is not None
        instrument_indices: NDArray = np.setdiff1d(np.arange(data.n_channels), data._lineage_channels_indices)
        channels = data.channels[instrument_indices]
        channels = np.char.add(np.array("Lineage_"), channels)
        df[channels] = data.expression_matrix[:, instrument_indices]

    df.to_csv(path, index = False)