import numpy as np


# The naive baseline calculated is based on taking
# the previous day's value as a prediction for each day
def calculate_naive_baseline(Y_validate, Y_test):
    # Y_validate and Y_test are both nx3 tensors
    # 3 -> maxtemp, avgtemp, mintemp in this order
    last_idx = Y_validate.size()[0] - 1
    
    maes = []
    
    for i in range(3):
        naive_predictions = []
        naive_predictions.append(Y_validate[last_idx, i].item())
        naive_predictions.extend(Y_test[:-1, i].tolist())
        
        naive_predictions = np.array(naive_predictions)
        correct_values = Y_test[:, i].detach().numpy()
        
        cur_mae = _mean_absolute_error(naive_predictions, correct_values)
        maes.append(cur_mae)
        
    return {"maxtemp": maes[0], "avgtemp": maes[1], "mintemp": maes[2]}
        
        
def _mean_absolute_error(a, b):
    err = a - b
    abs_err = np.abs(err)
    mean_abs_err = np.mean(abs_err)
    return mean_abs_err
    