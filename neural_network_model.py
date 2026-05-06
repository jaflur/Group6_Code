import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from itertools import product
from joblib import Parallel, delayed

# Import dataset and evaluation utilities
from preprocessing import X_train_processed, X_test_processed, y_train, y_test
from performance_plots import (
    plot_performance_tiers, generate_latex_table, 
    setup_style, calculate_and_plot_shap, export_model_parameters, plot_confusion_matrix
)

# Model Architecture
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_layers, neurons, dropout):
        super(MLP, self).__init__()
        layers = []
        in_dim = input_dim
        
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, neurons))
            layers.append(nn.BatchNorm1d(neurons))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = neurons
            
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

# Training and Evaluation Functions
def train_model(model, X, y, criterion, optimizer, device, epochs=30):
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        outputs = model(X).squeeze()
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

def evaluate_model(model, X, y):
    model.eval()
    with torch.no_grad():
        outputs = torch.sigmoid(model(X)).squeeze()
        probs = outputs.cpu().numpy()
        targets = y.cpu().numpy()
    
    ap_score = average_precision_score(targets, probs)
    return ap_score, probs

# Cross-Validation and Hyperparameter Tuning
def run_single_combination(params, X_gpu, y_gpu, skf, input_dim, pos_weight, device):
    fold_aps = []
    # Iterate over folds
    for train_idx, val_idx in skf.split(X_gpu.cpu(), y_gpu.cpu()):
        X_fold_train = X_gpu[train_idx]
        y_fold_train = y_gpu[train_idx]
        X_fold_val = X_gpu[val_idx]
        y_fold_val = y_gpu[val_idx]
        
        model = MLP(input_dim, params['hidden_layers'], params['neurons'], params['dropout']).to(device)
        optimizer = optim.Adam(model.parameters(), lr=params['learning_rate'])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        train_model(model, X_fold_train, y_fold_train, criterion, optimizer, device, epochs=30)
        fold_ap, _ = evaluate_model(model, X_fold_val, y_fold_val)
        fold_aps.append(fold_ap)
        
    return np.mean(fold_aps)

def tune_hyperparameters(X, y, device):
    print(f"Starting Grid Search on {device}...")
    
    param_grid = {
        'hidden_layers': [1, 2, 3],
        'neurons': [32, 64, 128, 256],
        'learning_rate': [0.01, 0.001, 0.0001],
        'dropout': [0.2, 0.5],
        'batch_size': [64, 128]
    }
    
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in product(*values)]
    
    # Move all data to GPU
    X_gpu = torch.tensor(X.values, dtype=torch.float32).to(device)
    y_gpu = torch.tensor(y.values, dtype=torch.float32).to(device)
    pos_weight = torch.tensor([(y == 0).sum() / (y == 1).sum()]).to(device)
    
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=23)
    
    print(f"Running {len(combinations)} combinations across 10-folds...")
    
    # Run grid search
    results = Parallel(n_jobs=-1, backend='threading', verbose=1)(
        delayed(run_single_combination)(p, X_gpu, y_gpu, skf, X.shape[1], pos_weight, device) 
        for p in combinations
    )
    
    best_idx = np.argmax(results)
    best_params = combinations[best_idx]
    print(f"\nFinal Best Params: {best_params} (Mean PR-AUC: {results[best_idx]:.4f})")
    return best_params

def tune_and_finalize_nn(device):
    print("Model missing. Starting tuning and training phase...")
    best_params = {'hidden_layers': 3, 'neurons': 256, 'learning_rate': 0.001, 'dropout': 0.2}
    
    tuned_params = tune_hyperparameters(X_train_processed, y_train, device)
    best_params.update(tuned_params)

    print("\nTraining final model on full dataset...")
    X_train_tensor = torch.tensor(X_train_processed.values, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).to(device)

    pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    final_model = MLP(X_train_processed.shape[1], best_params['hidden_layers'], best_params['neurons'], best_params['dropout']).to(device)
    optimizer = optim.Adam(final_model.parameters(), lr=best_params['learning_rate'])

    train_model(final_model, X_train_tensor, y_train_tensor, criterion, optimizer, device, epochs=100)
    
    # Save the entire model object
    torch.save(final_model, 'nn_best_model.pth')

    # Export specifications
    nn_spec = {
        **best_params,
        'input_dimension': X_train_processed.shape[1],
        'architecture': "MLP",
        'optimizer': "Adam",
        'loss_function': "BCEWithLogitsLoss (Weighted)",
        'final_epochs': 100
    }
    export_model_parameters('Neural_Network', nn_spec)
    
    return final_model

# Main Execution
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")

    model_path = 'nn_best_model.pth'
    
    if not os.path.exists(model_path):
        final_model = tune_and_finalize_nn(device)
    else:
        print("Loading existing Neural Network model...")
        final_model = torch.load(model_path, map_location=device, weights_only=False)
        final_model.eval()

    # Final Evaluation
    X_test_tensor = torch.tensor(X_test_processed.values, dtype=torch.float32).to(device)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).to(device)
    _, y_probs = evaluate_model(final_model, X_test_tensor, y_test_tensor)

    print("\nGenerating report artifacts...")
    plot_performance_tiers(y_test, y_probs, 'NN')
    plot_confusion_matrix(y_test, y_probs, 'NN')
    generate_latex_table(y_test, y_probs, 'NN')
    calculate_and_plot_shap(final_model, X_train_processed, y_train, X_test_processed, y_test, 'NN')

    print("Done. Neural Network evaluation complete.")
