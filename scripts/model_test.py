from copy import deepcopy
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

# Performs rolling origin evaluation on the given model
# predictions and maes are both dictionaries with "maxtemp", "avgtemp" and "mintemp" as keys
def test_model(X_validate, Y_validate, X_test, Y_test, model):
    final_model_weights, predictions = _rolling_origin_predict(X_validate, Y_validate, X_test, Y_test, model)
    maes = _calculate_maes(predictions, Y_test)
    
    return final_model_weights, predictions, maes

def _calculate_maes(predictions, Y_test):
    # Y_test contains three columns in the follwing order: maxtemp, avgtemp, mintemp
    mae = {}
    mae["maxtemp"] = _mean_absolute_error(torch.tensor(predictions["maxtemp"]), Y_test[:,0])
    mae["avgtemp"] = _mean_absolute_error(torch.tensor(predictions["avgtemp"]), Y_test[:,1])
    mae["mintemp"] = _mean_absolute_error(torch.tensor(predictions["mintemp"]), Y_test[:,2])
    
    return mae

def _mean_absolute_error(a, b):
    err = a - b
    abs_err = err.abs()
    mean_abs_err = abs_err.mean()
    mean_abs_err = mean_abs_err.item()
    return mean_abs_err
    

def _rolling_origin_predict(X_validate, Y_validate, X_test, Y_test, model):
    loss_fn = nn.MSELoss(reduction = "mean")
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-5)
    
    test_len = len(Y_test)
    predictions = {"maxtemp": [], "avgtemp": [], "mintemp": []}
    X_training = torch.empty_like(X_validate).copy_(X_validate)
    Y_training = torch.empty_like(Y_validate).copy_(Y_validate)
    
    
    for i in range(test_len):
        training_dataset = TensorDataset(X_training, Y_training)
        training_loader = DataLoader(training_dataset, batch_size=16, shuffle=True)
        
        model.train()
        
        for X, y in training_loader:
            pred = model(X)
            
            cur_loss = loss_fn(pred, y)
            
            # Backpropagation
            optimizer.zero_grad()
            cur_loss.backward()
            optimizer.step()
        
        cur_input = X_test[i]
        model.eval()
        with torch.no_grad():
            cur_input_unsq = cur_input.unsqueeze(0) # batch dimension added
            cur_predictions = model(cur_input_unsq)
            cur_predictions = cur_predictions[0] # get rid of unnecessary batch dimension
            predictions["maxtemp"].append(cur_predictions[0].item())
            predictions["avgtemp"].append(cur_predictions[1].item())
            predictions["mintemp"].append(cur_predictions[2].item())
            
        
        cur_input = cur_input.unsqueeze(0) # Add extra dimension for concatenation
        cur_expected_output = Y_test[i]
        cur_expected_output = cur_expected_output.unsqueeze(0) # Add extra dimension for concatenation
        X_training = torch.cat((X_training, cur_input))
        Y_training = torch.cat((Y_training, cur_expected_output))        
        
    final_model_weights = deepcopy(model.state_dict())
        
    return final_model_weights, predictions   