from math import floor
import torch

from data_preprocess import preprocess_data



# Takes a Pandas dataframe (and other parameters) as input
# Preprocesses the dataframe
# Returns many-to-one input-output pairs as pytorch tensors
def build_datasets(data, sequence_length, train_split, validate_split):
    data = preprocess_data(data)
    
    train_data, validate_data, test_data = _split_data(data, train_split, validate_split)
    
    X_train, Y_train = create_sequences(train_data, sequence_length)
    X_validate, Y_validate = create_sequences(validate_data, sequence_length)
    X_test, Y_test = create_sequences(test_data, sequence_length)
    
    return X_train, Y_train, X_validate, Y_validate, X_test, Y_test
    
# data should be a Pandas dataframe that contains columns 
# model_input features and model_output_features
# Creates input-output pairs that have a many-to-one relation
# the returned variables are pytorch tensors
def create_sequences(data, sequence_length):
    model_input_features = ["year_normalized", "day_sin", "day_cos",
                            "maxtemp_normalized", "avgtemp_normalized", "mintemp_normalized"] # 6 total
    model_output_features = ["maxtemp", "avgtemp", "mintemp"] # 3 total
    
    input_data = data[model_input_features]
    output_data = data[model_output_features]
                
    input_data = input_data.to_numpy(dtype = float) 
    output_data = output_data.to_numpy(dtype = float) 
    
    X = []
    Y = []
    
    for sequence_start in range(len(input_data) - sequence_length):
        x = input_data[sequence_start : sequence_start + sequence_length]
        y = output_data[sequence_start + sequence_length]
        
        X.append(x)
        Y.append(y)  
    
    X = torch.tensor(X, dtype=torch.float32) # model requires float32
    Y = torch.tensor(Y, dtype=torch.float32)
    
    if len(Y) < 366:
        print("Warning: sequence does not cover 366 days, a full cycle.")
    
    return X, Y
    
# data should be a Pandas dataframe
# train_split, validate_split should be fractions
# returns Pandas dataframes
def _split_data(data, train_split, validate_split):
    # Implements a chronological split
    total_size = len(data)
    train_size = floor(total_size * train_split)
    validate_size = floor(total_size * validate_split)
    test_size = total_size - train_size - validate_size
    
    train_start = 0
    validate_start = train_start + train_size
    test_start = validate_start + validate_size
    
    train_data = data.iloc[train_start : train_start + train_size]
    validate_data = data.iloc[validate_start : validate_start + validate_size]
    test_data = data.iloc[test_start : test_start + test_size]
    
    return train_data, validate_data, test_data
    