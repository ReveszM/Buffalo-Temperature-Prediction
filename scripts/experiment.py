# This file implements a simple model, data-loading and model-evaluation
# The goal was to experiment and learn before moving on to more robust and 
# complex models and more modular implementations
# This file might not run correctly anymore

from math import pi, sin, cos
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from data_load import load_data

def run():
    X_train, Y_train, X_validate, Y_validate, X_test, Y_test = _create_tensor_datasets(100, 0.7, 0.2)
    best_model_weights, train_history, validate_history = _train(X_train, Y_train, X_validate, Y_validate, ExperimentRNN())
    _plot_training(train_history, validate_history)
    
    model = ExperimentRNN()
    model.load_state_dict(best_model_weights)
    test_optimizer = torch.optim.Adam(model.parameters(), lr = 1e-5, weight_decay = 0)
    test_loss_fn = nn.MSELoss(reduction = "mean")
    predictions = _rolling_origin_prediction(X_validate, Y_validate, X_test, Y_test, model, test_loss_fn, test_optimizer)
    _calculate_statistics(predictions)
    _plot_results(predictions)
    
def _calculate_statistics(predictions):
    _calculate_statistics_one_feature(predictions, "maxtemp")
    _calculate_statistics_one_feature(predictions, "avgtemp")
    _calculate_statistics_one_feature(predictions, "mintemp")

    
def _calculate_statistics_one_feature(predictions, feature):
    print("Statistics for {0}:".format(feature))
    pred_series = pd.Series(predictions[feature])
    original_data = load_data()
    num_predictions = len(pred_series)
    start_idx = len(original_data[feature]) - num_predictions
    end_idx = len(original_data[feature]) - 1
    ground_truth = original_data[feature].iloc[start_idx : end_idx + 1].reset_index(drop = True)
    
    print("The MAE of our predictions is: {0}".format(_mean_absolute_error(pred_series, ground_truth)))
    
    predictions_yesterday = ground_truth.copy()
    for i in range(1, len(predictions_yesterday)):
        predictions_yesterday[i] = ground_truth[i - 1]
    predictions_yesterday = predictions_yesterday.drop(labels = [0])
    shorter_ground_truth = ground_truth.drop(labels = [0])
    
    print("The MAE of using the prior day's values as predictions: {0}".format(_mean_absolute_error(predictions_yesterday, shorter_ground_truth)))
    print()
    
def _mean_absolute_error(a, b):
    err = a - b
    abs_err = err.abs()
    mean_abs_err = abs_err.mean()
    return mean_abs_err
    
def _plot_results(predictions):
    _plot_result("maxtemp", predictions)
    _plot_result("avgtemp", predictions)
    _plot_result("mintemp", predictions)
    
def _plot_result(feature, predictions):
    original_data = load_data()
    original_data["date"] = pd.to_datetime(original_data[["year", "month", "day"]])
    pred_series = pd.Series(predictions[feature])
    num_predictions = len(pred_series)
    start_idx = len(original_data["date"]) - num_predictions
    end_idx = len(original_data["date"]) - 1
    
    fig, axes = plt.subplots(nrows = 2, figsize = (16, 2*6))
    
    ground_truth = original_data[feature].iloc[start_idx : end_idx + 1].reset_index(drop = True)
    abs_diff = []
    for i in range(num_predictions):
        diff = predictions[feature][i] - ground_truth[i]
        abs_diff.append(abs(diff))
    
    x = original_data["date"].iloc[start_idx : end_idx + 1].reset_index(drop = True)
    
    start_date = original_data["date"].iloc[start_idx]
    end_date = original_data["date"].iloc[end_idx]
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "SMS")
    axes[0].set_xticks(x_ticks)
    axes[1].set_xticks(x_ticks)
    axes[0].tick_params(axis = "x", labelrotation = 60)
    axes[1].tick_params(axis = "x", labelrotation = 60)
    axes[0].set_xlim(start_date, end_date)
    axes[1].set_xlim(start_date, end_date)
    
    axes[0].plot(x, ground_truth, label = "ground truth", color = "green")
    axes[0].plot(x, pred_series, label = "predictions", color = "red")
    axes[0].set_title(feature + ": Measured VS Predicted Values")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("temperature (C)")
    axes[0].grid()
    axes[0].legend()
    
    axes[1].plot(x, abs_diff)
    axes[1].set_title(feature + ": Absolue Difference of Measured and Predicted Values")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("Difference (C)")
    axes[1].grid()
    
    fig.savefig("experiment_"+feature, bbox_inches = "tight")
    
def _rolling_origin_prediction(X_validate, Y_validate, X_test, Y_test, model, loss_fn, optimizer):   
    test_len = len(Y_test)
    predictions = {"maxtemp": [], "avgtemp": [], "mintemp": []}
    X_training = torch.empty_like(X_validate).copy_(X_validate)
    Y_training = torch.empty_like(Y_validate).copy_(Y_validate)
    
    for i in range(test_len):
        training_dataset = TensorDataset(X_training, Y_training)
        training_loader = DataLoader(training_dataset, batch_size=16, shuffle=True)
        
        model.train()
        
        for batch_idx, (X, y) in enumerate(training_loader):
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
        cur_expected_output = Y_test[i].unsqueeze(0) # Add extra dimension for concatenation
        X_training = torch.cat((X_training, cur_input))
        Y_training = torch.cat((Y_training, cur_expected_output))        
        
    return predictions   
    
 

def _plot_training(train_history, validate_history):
    _plot_two(train_history["avg_loss"], validate_history["avg_loss"], "traing", "validate", "loss", "", "epoch")
    _plot_two(train_history["avg_eval"], validate_history["avg_eval"], "traing", "validate", "eval_AME", "", "epoch")
    
def _plot_two(y1, y2, label1, label2, title, y_label, x_label):
    fig, axes = plt.subplots()
    
    x = np.array(range(0, len(y1)))
    
    axes.plot(x, y1, label = label1)
    axes.plot(x, y2, label = label2)
    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.grid()
    axes.legend()
    fig.savefig("experiment"+title, bbox_inches = "tight")
    
    
def _train(X_train, Y_train, X_validate, Y_validate, model):
    train_dataset = TensorDataset(X_train, Y_train)
    validate_dataset = TensorDataset(X_validate, Y_validate)
        
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validate_loader = DataLoader(validate_dataset, batch_size=batch_size, shuffle=False)
    
    learning_rate = 1e-3
    max_epochs = 100
    lr_update_patience = 5
    stop_learning_patience = 10
    
    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate, weight_decay = 0)
    scheduler = ReduceLROnPlateau(optimizer, patience = lr_update_patience)
    loss_fn = nn.MSELoss(reduction = "mean")
    #loss_fn = nn.L1Loss(reduction = "mean")
    #loss_fn = nn.SmoothL1Loss(reduction = "mean", beta = 1.0)
    evaluate_fn = nn.L1Loss(reduction = "mean")
    
    train_history = {"avg_loss": [], "avg_eval": []}
    validate_history = {"avg_loss": [], "avg_eval": []}

    min_evaluate_eval = 0
    min_evaluate_eval_epoch = 0
    best_model_weights = None

    for i in range(max_epochs):
        print("Epoch {0}\n-------------------------------".format(i))
        tmp_train = _train_one_epoch(train_loader, model, loss_fn, evaluate_fn, optimizer)
        tmp_evaluate = _evaluate_one_epoch(validate_loader, model, loss_fn, evaluate_fn)
        scheduler.step(tmp_evaluate[1])

        train_history["avg_loss"].append(tmp_train[0])
        train_history["avg_eval"].append(tmp_train[1])

        validate_history["avg_loss"].append(tmp_evaluate[0])
        validate_history["avg_eval"].append(tmp_evaluate[1])

        if min_evaluate_eval > tmp_evaluate[1] or i == 0:
            min_evaluate_eval = tmp_evaluate[1]
            min_evaluate_eval_epoch = i
            best_model_weights = model.state_dict()

        if min_evaluate_eval_epoch + stop_learning_patience < i:
            break
    torch.save(best_model_weights, 'experiment_train_best_model_weights.pth')
    print("Training done")
    print("The lowest evaluate eval of {0} was echieved in epoch {1}".format(min_evaluate_eval, min_evaluate_eval_epoch)) 
    
    return best_model_weights, train_history, validate_history
    
    
def _evaluate_one_epoch(dataloader, model, loss_fn, evaluate_fn):
    model.eval()
    
    num_batches = len(dataloader)
    total_loss, total_eval = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)

            cur_loss = loss_fn(pred, y)
            cur_eval = evaluate_fn(pred, y)
            
            total_loss += cur_loss.item()
            total_eval += cur_eval.item()

    avg_loss = total_loss / num_batches
    avg_eval = total_eval / num_batches

    print("Evaluate: -- Avg. loss: {0} Avg. evaluation: {1}".format(avg_loss, avg_eval))
    return avg_loss, avg_eval
    
def _train_one_epoch(dataloader, model, loss_fn, evaluate_fn, optimizer):
    model.train()
    
    num_batches = len(dataloader)
    total_loss = 0
    total_eval = 0
        
    for batch_idx, (X, y) in enumerate(dataloader):
        pred = model(X)
        
        cur_loss = loss_fn(pred, y)
        cur_eval = evaluate_fn(pred, y)

        total_loss += cur_loss.item()
        total_eval += cur_eval.item()
        
        # Backpropagation
        optimizer.zero_grad()
        cur_loss.backward()
        optimizer.step()

    avg_loss = total_loss / num_batches
    avg_eval = total_eval / num_batches

    print("Train: -- Avg. loss: {0} Avg. evaluation: {1}".format(avg_loss, avg_eval))
    return avg_loss, avg_eval
    
# class ExperimentRNN(nn.Module):
    # def __init__(self):
        # super().__init__()
        # self.fc0 = nn.Linear(8, 16)
        # self.act0 = nn.Tanh()
        # self.rnn0 = nn.RNN(16, 32, num_layers = 1, batch_first = True)
        # self.fc1 = nn.Linear(32, 3)
        
    # def forward(self, x):
        # x = self.fc0(x)
        # x = self.act0(x)
        # x, _ = self.rnn0(x)
        # x = x[:, -1]
        # x = self.fc1(x)
        # return x
        
class ExperimentRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc0 = nn.Linear(8, 16)
        self.act0 = nn.Tanh()
        self.lstm0 = nn.LSTM(16, 32, num_layers = 2, batch_first = True)
        self.fc1 = nn.Linear(32, 3)
        
    def forward(self, x):
        x = self.fc0(x)
        x = self.act0(x)
        x, _ = self.lstm0(x)
        x = x[:, -1]
        x = self.fc1(x)
        return x
        
    
def _create_tensor_datasets(sequence_length, train_split, validate_split):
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
    
    return X_train, Y_train, X_validate, Y_validate, X_test, Y_test
    
def _create_sequences(data, sequence_length):
    input_data = data[["year_normalized", "month_sin", "month_cos", 
                "day_sin", "day_cos", "maxtemp_normalized", 
                "avgtemp_normalized", "mintemp_normalized"]] # 8 input features
    output_data = data[["maxtemp", "avgtemp", "mintemp"]] # 3 output features
                
    input_data = input_data.to_numpy(dtype = float)
    output_data = output_data.to_numpy(dtype = float) 
    
    X = []
    Y = []
    
    for sequence_start in range(len(input_data) - sequence_length):
        x = input_data[sequence_start : sequence_start + sequence_length]
        y = output_data[sequence_start + sequence_length]
        
        X.append(x)
        Y.append(y)  
    
    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)
    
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
            