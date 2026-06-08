import torch
import torch.nn as nn
import torch.nn.functional as f
import numpy as np
import pandas as pd
from deeplearning_pytorch_dataset_class_main import GetDataset
from data_processing_torch_2 import DatasetProcess
from torch.utils.data import Dataset, DataLoader,random_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


class NeuralNetwork(nn.Module):
    def __init__(self,input_size,hidden_layer_size,output_size,dropout):
        super(NeuralNetwork,self).__init__()
        self.first_layer = nn.Linear(input_size,hidden_layer_size)
        self.second_layer = nn.Linear(hidden_layer_size,output_size)
        self.dropout = nn.Dropout(dropout)
        # self.batchnorm = nn.BatchNorm1d(10)
        
    def forward(self,x):
        x = f.relu(self.first_layer(x))
        # x = self.batchnorm(x)
        x = self.dropout(x)
        x = self.second_layer(x)
        return x.squeeze() 
