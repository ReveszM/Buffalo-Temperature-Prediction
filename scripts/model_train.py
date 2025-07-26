from copy import deepcopy
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Returns the best model weights for the given model type
# and two dictionaries containing train and validate metrics 
# for each epoch
def train_model(model, X_train, Y_train, X_validate, Y_validate, l2penalty, loss_fn_name = "MSE"):
    train_dataset = TensorDataset(X_train, Y_train)
    validate_dataset = TensorDataset(X_validate, Y_validate)
        
    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validate_loader = DataLoader(validate_dataset, batch_size=batch_size, shuffle=False)
    
    learning_rate = 1e-3
    max_epochs = 200
    lr_update_patience = 5
    stop_learning_patience = 10
    
    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate, weight_decay = l2penalty)
    scheduler = ReduceLROnPlateau(optimizer, patience = lr_update_patience)
    if loss_fn_name == "MSE":
        loss_fn = nn.MSELoss(reduction = "mean")
    else:
        loss_fn = nn.L1Loss(reduction = "mean")
    evaluate_fn = nn.L1Loss(reduction = "mean")
    
    # data for each epoch of training
    train_history = {"avg_loss": [], "avg_mae": []}
    validate_history = {"avg_loss": [], "avg_mae": []}

    min_validate_avg_mae = 0
    min_validate_avg_mae_epoch = 0
    best_model_weights = None

    for i in range(max_epochs):
        cur_train_avg_loss, cur_train_avg_mae = _train_one_epoch(train_loader, model, loss_fn, evaluate_fn, optimizer)
        cur_validate_avg_loss, cur_validate_avg_mae = _validate_one_epoch(validate_loader, model, loss_fn, evaluate_fn)
        scheduler.step(cur_validate_avg_mae)

        train_history["avg_loss"].append(cur_train_avg_loss)
        train_history["avg_mae"].append(cur_train_avg_mae)

        validate_history["avg_loss"].append(cur_validate_avg_loss)
        validate_history["avg_mae"].append(cur_validate_avg_mae)

        if min_validate_avg_mae > cur_validate_avg_mae or i == 0:
            min_validate_avg_mae = cur_validate_avg_mae
            min_validate_avg_mae_epoch = i
            best_model_weights = deepcopy(model.state_dict())
            # without deepcopy, best_model_weights would also keep updating

        if min_validate_avg_mae_epoch + stop_learning_patience < i:
            break
    
    return best_model_weights, train_history, validate_history
    
      
def _train_one_epoch(dataloader, model, loss_fn, evaluate_fn, optimizer):
    model.train()
    
    num_batches = len(dataloader)
    total_loss, total_mae = 0, 0
        
    for (X, y) in dataloader:
        pred = model(X)
        
        cur_loss = loss_fn(pred, y)
        cur_mae = evaluate_fn(pred, y)

        total_loss += cur_loss.item()
        total_mae += cur_mae.item()
        
        # Backpropagation
        optimizer.zero_grad()
        cur_loss.backward()
        optimizer.step()

    avg_loss = total_loss / num_batches
    avg_mae = total_mae / num_batches

    return avg_loss, avg_mae
    
    
def _validate_one_epoch(dataloader, model, loss_fn, evaluate_fn):
    model.eval()
    
    num_batches = len(dataloader)
    total_loss, total_mae = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)

            cur_loss = loss_fn(pred, y)
            cur_mae = evaluate_fn(pred, y)
            
            total_loss += cur_loss.item()
            total_mae += cur_mae.item()

    avg_loss = total_loss / num_batches
    avg_mae = total_mae / num_batches

    return avg_loss, avg_mae