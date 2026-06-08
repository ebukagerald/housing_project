import numpy as np
import pandas as pd
import math
import logging
from pandas.api.types import is_numeric_dtype
from data_processing_torch_2 import DatasetProcess
logging.basicConfig(level=logging.ERROR)


class Predict:
    def __init__(self, features): 
        self.features = features
        # self.prepare()

        fullpath = "/home/ebuka/Downloads/Housing.csv"
        data_class = DatasetProcess(fullpath,"price" ,0.7) 
        filename,filename_test =  data_class.transform_columns()
        self.all_columns, self.training_scale = data_class.predict_values()
        dataset_columns = self.all_columns.columns
        
    
    def category_to_binary(self):
        """Converts neccessary columns to bits (0 & 1)"""
        main_column= ['price','area','bedrooms','bathrooms','stories','mainroad','guestroom','basement','hotwaterheating','airconditioning','parking','prefarea','furnishingstatus']

        # to get the dummies columns names & normal column names
        
        column_dict = {}
        main_column_dict = {}
        training_scale = self.training_scale.copy()
        
        for i in self.all_columns.columns:
            column_dict[i]=0 
        
        
        for p in main_column:
            main_column_dict[p]=0 
        for idx,k in enumerate(main_column_dict):
            main_column_dict[k] = self.features[idx]  

        column_dict['mainroad'] = 1 if main_column_dict['mainroad'] == 'yes' else 0
        column_dict['guestroom'] = 1 if main_column_dict['guestroom'] == 'yes' else 0
        column_dict['basement'] = 1 if main_column_dict['basement'] == 'yes' else 0
        column_dict['hotwaterheating'] = 1 if main_column_dict['hotwaterheating'] == 'yes' else 0
        column_dict['airconditioning'] = 1 if main_column_dict['airconditioning'] == 'yes' else 0
        column_dict['prefarea'] = 1 if main_column_dict['prefarea'] == 'yes' else 0
        column_dict['price'] = float(((main_column_dict['price'] - training_scale['price']['min'])/ (training_scale['price']['max'] - training_scale['price']['min'])))
        column_dict['area'] = float(((main_column_dict['area'] - training_scale['area']['min'])/ (training_scale['area']['max'] - training_scale['area']['min'])))
        column_dict['bedrooms'] = float(((main_column_dict['bedrooms'] - training_scale['bedrooms']['min'])/ (training_scale['bedrooms']['max'] - training_scale['bedrooms']['min'])))
        column_dict['bathrooms'] = float(((main_column_dict['bathrooms'] - training_scale['bathrooms']['min'])/ (training_scale['bathrooms']['max'] - training_scale['bathrooms']['min'])))
        column_dict['stories'] = float(((main_column_dict['stories'] - training_scale['stories']['min'])/ (training_scale['stories']['max'] - training_scale['stories']['min'])))
        column_dict['parking'] =float(( (main_column_dict['parking'] - training_scale['parking']['min'])/ (training_scale['parking']['max'] - training_scale['parking']['min'])))
        column_dict['furnishingstatus_furnished'] = 1 if main_column_dict['furnishingstatus'] == 'furnished' else 0
        column_dict['furnishingstatus_semi-furnished'] = 1 if main_column_dict['furnishingstatus'] == 'semi-furnished' else 0
        column_dict['furnishingstatus_unfurnished'] = 1 if main_column_dict['furnishingstatus'] == 'unfurnished' else 0
        
        values_only = []
        for i in column_dict:
            values_only.append(column_dict[i])
       
        return values_only, training_scale


class DatasetError(Exception):
    """ Base class for errors """
    pass






