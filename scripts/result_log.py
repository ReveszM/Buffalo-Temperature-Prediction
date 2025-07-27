import os
import csv
import torch

from result_graph import graph_model

_summary_file = "..\summary.csv"


# Creates the following logs:
# - A directory for the specific model that contains the model's weights and performance visualizations
# - Adds a line to the _summary_file that describes the architecture and performance of the model
def log_model(data, sequence_length, cell_type, num_layers, hidden_size, l2penalty, 
    naive_maes, test_maes, test_predictions, train_history, validate_history, model_weights):
        
    _create_directory_if_doesnt_exist("..\models")
    model_directory = _get_name_model_directory(sequence_length, cell_type, num_layers, hidden_size, l2penalty)
    _create_directory_if_doesnt_exist(model_directory)
    
    torch.save(model_weights, model_directory + '\model_weights.pth')
    graph_model(data, model_directory, test_predictions, train_history, validate_history)
    
    _set_up_summary_if_doesnt_exist()
    _add_to_summary(sequence_length, cell_type, num_layers, hidden_size, l2penalty, 
        naive_maes, test_maes) # this should be the last step <= This is used to
    # verify that the model has been trained, tested and saved properly
        
        
# Check whether a model with the specified parameters
# have been trained before
def in_trained(trained, sequence_length, cell_type, num_layers, hidden_size, l2penalty):
    return ((str(sequence_length), cell_type, str(num_layers), str(hidden_size), str(l2penalty)) in trained)

# Returns a set containing tuples that describe the models that have already
# been trained
def load_trained():
    ret_val = set()
    
    summary_file_exists = os.path.isfile(_summary_file)
    if not summary_file_exists:
        return ret_val
    
    with open(_summary_file, newline='') as csvfile:
        spamreader = csv.reader(csvfile)
        headers = next(spamreader)
        for cur_row in spamreader:
            ret_val.add(tuple(cur_row[-5:]))
            # List converted to tuple so it 
            # can be added to set
            # We only add the parameters that are needed
            # to describe the model
    return ret_val


def _set_up_summary_if_doesnt_exist():
    summary_file_exists = os.path.isfile(_summary_file)
    if not summary_file_exists:
        with open(_summary_file, 'a', newline='') as csvfile:
            # 'a' selected instead of 'w' because this way even if the code malfunctiones
            # preexisting results won't be deleted
            spamwriter = csv.writer(csvfile)
            headers = ["avg_mae", "maxtemp_mae", "avgtemp_mae", "mintemp_mae", "maxtemp_mae_improvement", 
            "avgtemp_mae_improvement", "mintemp_mae_improvement", "sequence_length", "cell_type", 
            "num_layers", "hidden_size", "l2penalty"]
            spamwriter.writerow(headers)

def _add_to_summary(sequence_length, cell_type, num_layers, hidden_size, l2penalty, 
        naive_maes, test_maes):
    avg_mae = _calculate_avg_mae(test_maes)
    improvements = _calculate_improvements(test_maes, naive_maes)
    
    to_write = []
    to_write.append(avg_mae)
    to_write.append(test_maes["maxtemp"])
    to_write.append(test_maes["avgtemp"])
    to_write.append(test_maes["mintemp"])
    to_write.extend(improvements)
    to_write.append(sequence_length)
    to_write.append(cell_type)
    to_write.append(num_layers)
    to_write.append(hidden_size)
    to_write.append(l2penalty)
    
    with open(_summary_file, 'a', newline='') as csvfile:
        spamwriter = csv.writer(csvfile)
        spamwriter.writerow(to_write)
    
    
def _calculate_avg_mae(test_maes):
    sum_maes = test_maes["maxtemp"] + test_maes["avgtemp"] + test_maes["mintemp"]
    avg = sum_maes / 3
    return avg
    
def _calculate_improvements(test_maes, naive_maes):
    results = []
    features = ["maxtemp", "avgtemp", "mintemp"]
    for feature in features:
        diff = naive_maes[feature] - test_maes[feature]
        improvement = diff / naive_maes[feature] * 100
        results.append(improvement)
    return results
    
def _get_name_model_directory(sequence_length, cell_type, num_layers, hidden_size, l2penalty):
    name = "seqlen{0}-cell{1}-numlay{2}-hids{3}-l2p{4}".format(sequence_length,
        cell_type, num_layers, hidden_size, l2penalty)
    return "..\models\{0}".format(name)
    
def _create_directory_if_doesnt_exist(dir_name):
    try:
        os.mkdir(dir_name)
    except FileExistsError:
        pass
    