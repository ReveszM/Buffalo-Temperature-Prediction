import csv




def in_trained(trained, sequence_length, cell_type, num_layers, hidden_size, l2penalty):
    return ((str(sequence_length), cell_type, str(num_layers), str(hidden_size), str(l2penalty)) in trained)

# Returns a set containing tuples that describe the models that have already
# been trained
def load_trained():
    ret_val = set()
    with open("..\done_training.csv", newline='') as csvfile:
        spamreader = csv.reader(csvfile)
        for cur_row in spamreader:
            ret_val.add(tuple(cur_row))
            # List converted to tuple so it 
            # can be added to set
    return ret_val

# Logs that the model with the specified parameters have been trained
def training_done(sequence_length, cell_type, num_layers, hidden_size, l2penalty):
    with open("..\done_training.csv", 'a', newline='') as csvfile:
        spamwriter = csv.writer(csvfile)
        row_to_write = [sequence_length, cell_type, num_layers, hidden_size, l2penalty]
        spamwriter.writerow(row_to_write)