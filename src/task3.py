import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from task1 import X_cv_raw, y_cv_raw, X_test_raw, y_test_raw
from task2 import normalizer, loader, modeler


def trainer(model, train_loader, X_val_t, y_val_t,
                epochs=200, lr=1e-3):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for X_batch, y_batch in train_loader:
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_losses.append(epoch_loss / n_batches)
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        val_losses.append(val_loss)
    return train_losses, val_losses

K = 5
fold_size = len(X_cv_raw) // K
fold_indices = [np.arange(i * fold_size, (i + 1) * fold_size) for i in range(K)]
if K * fold_size < len(X_cv_raw):
    fold_indices[-1] = np.arange((K - 1) * fold_size, len(X_cv_raw))
cv_rmses = []
cv_train_curves = []
cv_val_curves = []
for fold in range(K):
    val_idx   = fold_indices[fold]
    train_idx = np.concatenate([fold_indices[j] for j in range(K) if j != fold])

    (X_tr_n, y_tr_n, X_val_n, y_val_n,
     X_mean, X_std, y_mean, y_std) = normalizer(
        X_cv_raw[train_idx], y_cv_raw[train_idx],
        X_cv_raw[val_idx],   y_cv_raw[val_idx],)
    
    train_loader = loader(X_tr_n, y_tr_n)
    X_val_t = torch.tensor(X_val_n, dtype=torch.float32)
    y_val_t = torch.tensor(y_val_n, dtype=torch.float32).unsqueeze(1)

    torch.manual_seed(fold)
    model = modeler(n_hidden_layers=3)
    train_losses, val_losses = trainer(model, train_loader, X_val_t, y_val_t)
    cv_train_curves.append(train_losses)
    cv_val_curves.append(val_losses)

    model.eval()
    with torch.no_grad():
        pred_norm = model(X_val_t).squeeze().numpy()
    pred_orig = pred_norm * y_std + y_mean  # denormalize
    fold_rmse = np.sqrt(np.mean((y_cv_raw[val_idx] - pred_orig) ** 2))
    cv_rmses.append(fold_rmse)
    print(f"Fold {fold + 1}: val RMSE = {fold_rmse:.2f} sec")
print(f"\nCV RMSE: {np.mean(cv_rmses):.2f} +/- {np.std(cv_rmses):.2f} sec")