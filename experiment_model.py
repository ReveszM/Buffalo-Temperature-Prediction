# This file implements a simple model, and data-loading and model-evaluation
# The goal it to experiment before moving on to more robust and 
# complex models, data-loading, and evaluation

from math import pi, sin, cos
import numpy as np
import torch

from data_load import load_data


def _create_dataloaders(sequence_length, train_split, validate_split):
    data = load_data()

    data = _normalize_column(data, "maxtemp")
    data = _normalize_column(data, "avgtemp")
    data = _normalize_column(data, "mintemp")
    data = _normalize_column(data, "year")
    data = _sin_cos_encode_month(data)
    data = _sin_cos_encode_day(data)
    
    train_data, validate_data, test_data = _split_data(data, train_split, validate_split)
    
    X_train, Y_train = _create_sequences(train_data, sequence_length)
    X_validate, Y_validate = _create_sequences(validate_data, sequence_length)
    X_test, Y_test = _create_sequences(test_data, sequence_length)
    

    
    
def _create_sequences(data, sequence_length):
    input_data = data[["year_normalized", "month_sin", "month_cos", 
                "day_sin", "day_cos", "maxtemp_normalized", 
                "avgtemp_normalized", "mintemp_normalized"]]
    output_data = data[["maxtemp", "avgtemp", "mintemp"]]
                
    input_data = input_data.to_numpy(dtype = float)
    output_data = output_data.to_numpy(dtype = float) 
    
    X = []
    Y = []
    
    for sequence_start in range(len(input_data) - sequence_length):
        x = input_data[sequence_start : sequence_start + sequence_length]
        y = output_data[sequence_start + sequence_length]
        
        X.append(x)
        Y.append(y)  
    
    X = torch.tensor(X, dtype=torch.float64)
    Y = torch.tensor(Y, dtype=torch.float64)
    
    if len(Y) < 366:
        print("Warning: one of the data splits does not cover 366 days, a full cycle.")
    
    return X, Y
    
def _split_data(data, train_split, validate_split):
    # Implements a chronological split
    total_size = len(data)
    train_size = int(total_size * train_split)
    validate_size = int(total_size * validate_split)
    test_size = total_size - train_size - validate_size
    
    train_start = 0
    validate_start = train_start + train_size
    test_start = validate_start + validate_size
    
    train_data = data[train_start : train_start + train_size]
    validate_data = data[validate_start : validate_start + validate_size]
    test_data = data[test_start : test_start + test_size]
    
    return train_data, validate_data, test_data

    
def _normalize_column(data, column):
    cur_max = data[column].max()
    cur_min = data[column].min()
    difference = cur_max - cur_min
    new_name = column + "_normalized"
    data[new_name] = (data[column] - cur_min) / difference
    return data
    
def _sin_cos_encode_month(data):
    month_sin = []
    month_cos = []
    for i in range(len(data)):
        cur_month = data.iloc[i]["month"]
        month_sin.append(sin(2 * pi * cur_month/ 12))
        month_cos.append(cos(2 * pi * cur_month/ 12))
    data["month_sin"] = month_sin
    data["month_cos"] = month_cos
    return data
    
def _sin_cos_encode_day(data):
    month_lengths = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    day_sin = []
    day_cos = []
    

    for i in range(len(data)):
        cur_year = data.iloc[i]["year"]
        if _is_leap_year(cur_year):
            month_lengths[2] = 29
        else:
            month_lengths[2] = 28
            
        cur_month = int(data.iloc[i]["month"])
        cur_month_length = month_lengths[cur_month]
        
        cur_day = data.iloc[i]["day"]
        
        day_sin.append(sin(2 * pi * cur_day / cur_month_length))
        day_cos.append(cos(2 * pi * cur_day / cur_month_length))
        
    data["day_sin"] = day_sin
    data["day_cos"] = day_cos
        
    return data
    
def _is_leap_year(year):
    if year % 4 != 0:
        return False
    else:
        if year % 100 != 0:
            return True
        else:
            if year % 400 != 0:
                return False
            else:
                return True
            