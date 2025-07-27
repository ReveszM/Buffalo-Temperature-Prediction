import itertools
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn

from data_load import load_data
from datasets_build import build_datasets
from model_train import train_model
from model_test import test_model
from naive_baseline_calculate import calculate_naive_baseline
import result_log

# Executes grid search over the below defined hyperparameters
def run():
    data = load_data()
    
    sequence_lengths = [1, 3, 10, 30]
    cell_types = ["rnn", "lstm"]
    num_layers_s = [1, 2]
    hidden_sizes = [32, 64, 128]
    l2penalties = [0, 1e-5, 1e-4, 1e-3]
    
    
    # for testing
    # sequence_lengths = [2]
    # cell_types = ["rnn", "lstm"]
    # num_layers_s = [1]
    # hidden_sizes = [32]
    # l2penalties = [0, 1e-3, 1e-5]
    
    trained = result_log.load_trained()
    
    for sequence_length in sequence_lengths:
        X_train, Y_train, X_validate, Y_validate, X_test, Y_test = build_datasets(data, sequence_length, 0.7, 0.2)
        
        naive_maes = calculate_naive_baseline(Y_validate, Y_test)
        
        for cell_type, num_layers, hidden_size, l2penalty in itertools.product(cell_types, num_layers_s, hidden_sizes, l2penalties):
            if result_log.in_trained(trained, sequence_length, cell_type, num_layers, hidden_size, l2penalty):
                continue
            
            model = Model(cell_type, hidden_size, num_layers)
            best_model_weights, train_history, validate_history = train_model(model, X_train, Y_train, X_validate, Y_validate, l2penalty)
            model = Model(cell_type, hidden_size, num_layers)
            model.load_state_dict(best_model_weights)
            best_model_weights, test_predictions, test_maes = test_model(X_validate, Y_validate, X_test, Y_test, model)
            
            result_log.log_model(data, sequence_length, cell_type, num_layers, hidden_size, l2penalty, 
                naive_maes, test_maes, test_predictions, train_history, validate_history, best_model_weights)
            print(sequence_length, cell_type, num_layers, hidden_size, l2penalty, "done")
    
    print("Grid search done.")
    return

        
        
class Model(nn.Module):
    def __init__(self, cell_type, hidden_size, num_layers):
        super().__init__()
        self.fc0 = nn.Linear(6, 8)
        self.act0 = nn.Tanh()
        if cell_type == "rnn":
            self.cell0 = nn.RNN(8, hidden_size, num_layers = num_layers, batch_first = True)
        elif cell_type == "lstm":
            self.cell0 = nn.LSTM(8, hidden_size, num_layers = num_layers, batch_first = True)
        self.fc1 = nn.Linear(hidden_size, 3)
        
        self._init_fc_weights()
        
    def _init_fc_weights(self):
        nn.init.xavier_uniform_(self.fc0.weight)
        nn.init.xavier_uniform_(self.fc1.weight)
        
    def forward(self, x):
        x = self.fc0(x)
        x = self.act0(x)
        x, _ = self.cell0(x)
        x = x[:, -1]
        x = self.fc1(x)
        return x