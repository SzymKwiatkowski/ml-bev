from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd

import datasets.nuscenes_dataset


class LearningDataset(Dataset):
    def __init__(self,
                 data):
        super().__init__()

        self._data = data

    # TODO: Return x,y of dataset
    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        return None, None