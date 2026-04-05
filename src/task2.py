import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

def normalizer(X_train, y_train, X_val, y_val):
    X_mean, X_std = X_train.mean(axis=0), X_train.std(axis=0)
    y_mean, y_std = y_train.mean(), y_train.std()
    return (
        (X_train - X_mean) / X_std,
        (y_train - y_mean) / y_std,
        (X_val   - X_mean) / X_std,
        (y_val   - y_mean) / y_std,
        X_mean, X_std, y_mean, y_std,
    )

def loader(X, y, batch_size=32, shuffle=True):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def modeler(n_hidden_layers=3):
    widths = [32, 16, 8][:n_hidden_layers]
    layers = []
    d_input = 5
    for w in widths:
        layers.append(nn.Linear(d_input, w))
        layers.append(nn.ReLU())
        d_input = w
    layers.append(nn.Linear(d_input, 1))
    return nn.Sequential(*layers)