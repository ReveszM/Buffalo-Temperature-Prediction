import pandas as pd
import matplotlib.pyplot as plt

# Creates the following graphs:
# - Predictions VS ground truth values for the entire test period
# - Daily absolute errors for the entire test period
# - Rolling average of absolute error for the entire test period for examining cyclicality
# - MAE and loss VS epoch graphs to track training
def graph_model(data, model_directory, test_predictions, train_history, validate_history):
    data["date"] = pd.to_datetime(data[["year", "month", "day"]]) # Column we can use as x axis in visualizations
    
    _graph_prediction_vs_correct(model_directory, data, test_predictions)
    _graph_abs_error_daily(model_directory, data, test_predictions)
    _graph_abs_error_rolling(model_directory, data, test_predictions)
    _graph_training_and_validation(model_directory, train_history, validate_history)

    
    
# from model_train
# train_history = {"avg_loss": [], "avg_mae": []}
# validate_history = {"avg_loss": [], "avg_mae": []}
def _graph_training_and_validation(model_directory, train_history, validate_history):
    _graph_loss_or_mae(model_directory, train_history, validate_history, "avg_loss")
    _graph_loss_or_mae(model_directory, train_history, validate_history, "avg_mae")
    
def _graph_loss_or_mae(model_directory, train_history, validate_history, feature):
    fig, axes = plt.subplots(figsize = (10, 8))
    
    y1 = train_history[feature]
    y2 = validate_history[feature]
    x = [i for i in range(1, len(y1) + 1)]
    
    axes.plot(x, y1, label = "Training {0}".format(feature))
    axes.plot(x, y2, label = "Validation {0}".format(feature))
    axes.set_title("Training VS Validation {0}".format(feature))
    axes.set_xlabel("epoch")
    axes.set_ylabel(feature)
    axes.grid()
    axes.legend()
    fig.savefig(model_directory + "\\train_val_{0}".format(feature), bbox_inches = "tight")
    plt.close(fig)
    
    
def _graph_prediction_vs_correct(model_directory, data, predictions):
    fig, axes = plt.subplots(nrows = 3, figsize = (16, 3*6))
    
    predictions_len = len(predictions["maxtemp"])
    data_len = len(data)
    
    start_idx = data_len - predictions_len
    end_idx = data_len
    
    start_date = data["date"].iloc[start_idx]
    end_date = data["date"].iloc[end_idx - 1]
    
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "1SMS")
        
    features = ["maxtemp", "avgtemp", "mintemp"]
    for i in range(3):
        feature = features[i]
        
        axes[i].plot(data["date"].iloc[start_idx : end_idx], data[feature].iloc[start_idx : end_idx],
            label = "ground truth", color = "green")
        axes[i].plot(data["date"].iloc[start_idx : end_idx], predictions[feature], 
            label = "prediction", color = "blue")
            
        axes[i].set_xticks(x_ticks)
        axes[i].tick_params(axis = "x", labelrotation = 60)
        axes[i].set_xlim(start_date, end_date)
        axes[i].legend(fontsize = 10)
        axes[i].set_title("Predicted VS True {0}".format(feature), size = "20")
        axes[i].set_ylabel("{0} (C)".format(feature), size = "15")
        axes[i].set_xlabel("Date", size = "15")
    
    fig.tight_layout()
    fig.savefig(model_directory + "//predictions_vs_ground_truth")
    plt.close(fig)
    
    
def _graph_abs_error_daily(model_directory, data, predictions):
    fig, axes = plt.subplots(nrows = 3, figsize = (16, 3*6))
    
    predictions_len = len(predictions["maxtemp"])
    data_len = len(data)
    
    start_idx = data_len - predictions_len
    end_idx = data_len
    
    start_date = data["date"].iloc[start_idx]
    end_date = data["date"].iloc[end_idx - 1]
    
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "1SMS")
        
    features = ["maxtemp", "avgtemp", "mintemp"]
    for i in range(3):
        feature = features[i]
        
        abs_error = _calculate_abs_error(data, predictions, feature, start_idx, end_idx)
        
        axes[i].plot(data["date"].iloc[start_idx : end_idx], abs_error, 
            label = "absolute_error", color = "grey")
            
        axes[i].set_xticks(x_ticks)
        axes[i].tick_params(axis = "x", labelrotation = 60)
        axes[i].set_xlim(start_date, end_date)
        axes[i].legend(fontsize = 10)
        axes[i].set_title("Absolute Error of {0}".format(feature), size = "20")
        axes[i].set_ylabel("Absolute Error (C)", size = "15")
        axes[i].set_xlabel("Date", size = "15")
    
    fig.tight_layout()
    fig.savefig(model_directory + "\\daily_absolute_errors")
    plt.close(fig)
    
def _graph_abs_error_rolling(model_directory, data, predictions):
    fig, axes = plt.subplots(nrows = 3, figsize = (16, 3*6))
    
    predictions_len = len(predictions["maxtemp"])
    data_len = len(data)
    
    start_idx = data_len - predictions_len
    end_idx = data_len
    
    start_date = data["date"].iloc[start_idx]
    end_date = data["date"].iloc[end_idx - 1]
    
    x_ticks = pd.date_range(start = start_date,
        end = end_date, freq = "1SMS")
        
    features = ["maxtemp", "avgtemp", "mintemp"]
    for i in range(3):
        feature = features[i]
        
        abs_error = _calculate_abs_error(data, predictions, feature, start_idx, end_idx)
        abs_error_rolling_avg = abs_error.rolling(window = 30, min_periods = 1, center = True,
                                closed = "neither").mean()
        
        axes[i].plot(data["date"].iloc[start_idx : end_idx], abs_error_rolling_avg, 
            label = "rolling_absolute_error", color = "grey")
            
        axes[i].set_xticks(x_ticks)
        axes[i].tick_params(axis = "x", labelrotation = 60)
        axes[i].set_xlim(start_date, end_date)
        axes[i].legend(fontsize = 10)
        axes[i].set_title("Rolling Average of the Absolute Error of {0}".format(feature), size = "20")
        axes[i].set_ylabel("Absolute Error Average (C)", size = "15")
        axes[i].set_xlabel("Date", size = "15")
    
    fig.tight_layout()
    fig.savefig(model_directory + "\\rolling_absolute_errors")
    plt.close(fig)
    
def _calculate_abs_error(data, predictions, feature, start_idx, end_idx):
    prediction_series = pd.Series(predictions[feature], index = [i for i in range(start_idx, end_idx)])
    error = data[feature].iloc[start_idx : end_idx] - prediction_series
    abs_error = error.abs()   
    
    return abs_error