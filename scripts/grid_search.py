import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn

from data_load import load_data
from datasets_build import build_datasets
from model_train import train_model
from model_test import test_model
from naive_baseline_calculate import calculate_naive_baseline

def run():
    data = load_data()
    X_train, Y_train, X_validate, Y_validate, X_test, Y_test = build_datasets(data, 10, 0.7, 0.2)  
    
    best_model_weights, train_history, validate_history = train_model(ExperimentRNN(), X_train, Y_train, X_validate, Y_validate, 0)
    _plot_training(train_history, validate_history)
    
    model = ExperimentRNN()
    model.load_state_dict(best_model_weights)
    best_model_weights, predictions, maes = test_model(X_validate, Y_validate, X_test, Y_test, model)
    
    naive_maes = calculate_naive_baseline(Y_validate, Y_test)
        
class ExperimentRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc0 = nn.Linear(6, 8)
        self.act0 = nn.Tanh()
        self.rnn0 = nn.RNN(8, 32, num_layers = 1, batch_first = True)
        self.fc1 = nn.Linear(32, 3)
        
    def forward(self, x):
        x = self.fc0(x)
        x = self.act0(x)
        x, _ = self.rnn0(x)
        x = x[:, -1]
        x = self.fc1(x)
        return x
        
# class ExperimentRNN(nn.Module):
    # def __init__(self):
        # super().__init__()
        # self.fc0 = nn.Linear(6, 16)
        # self.act0 = nn.Tanh()
        # self.lstm0 = nn.LSTM(16, 32, num_layers = 1, batch_first = True)
        # self.fc1 = nn.Linear(32, 3)
        
    # def forward(self, x):
        # x = self.fc0(x)
        # x = self.act0(x)
        # x, _ = self.lstm0(x)
        # x = x[:, -1]
        # x = self.fc1(x)
        # return x
        
        
        
def _plot_training(train_history, validate_history):
    _plot_two(train_history["avg_loss"], validate_history["avg_loss"], "traing", "validate", "loss", "", "epoch")
    _plot_two(train_history["avg_mae"], validate_history["avg_mae"], "traing", "validate", "avg_mae", "", "epoch")
    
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