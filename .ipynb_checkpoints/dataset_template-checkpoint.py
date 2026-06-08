import torch
import torch.nn as nn
import torch.nn.functional as f
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader,random_split
from data_processing_torch import DatasetProcess,DatasetError
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

class GetDataset(Dataset):
    def __init__(self,train_data,target_column = None, transform=None ):
        #self.dataset = pd.read_csv(train_data)
        self.dataset = train_data
        self.transform = transform
        self.target_column = target_column 
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self,idx):
        row = self.dataset.iloc[idx]

        if self.target_column:
            target = row[self.target_column]
            feature = row.drop(self.target_column)

            if self.transform:
                feature = self.transform(feature)
            
            target = torch.tensor(target, dtype=torch.float32)
            feature = torch.tensor(feature.values, dtype=torch.float32)

            return feature, target
        else:
            feature = row.values
            if self.transform:
                feature = self.transform(feature)
            feature = torch.tensor(feature, dtype=torch.float32)
            return feature
