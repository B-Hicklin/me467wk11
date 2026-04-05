import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

from task1 import X_cv_raw, y_cv_raw, X_test_raw, y_test_raw
from task2 import normalizer, loader, modeler
from task3 import trainer
from task4 import X_cv_n, y_cv_n, X_test_n, y_test_n, X_mean, X_std, y_mean, y_std, nn_rmse


X_cv_aug   = np.column_stack([X_cv_n,   np.ones(len(X_cv_n))])
X_test_aug = np.column_stack([X_test_n, np.ones(len(X_test_n))])
w_lin = np.linalg.lstsq(X_cv_aug, y_cv_n, rcond=None)[0]

y_pred_lin_norm = X_test_aug @ w_lin
y_pred_lin_orig = y_pred_lin_norm * y_std + y_mean
lin_rmse = np.sqrt(np.mean((y_test_raw - y_pred_lin_orig) ** 2))
print(f"Linear baseline test RMSE: {lin_rmse:.2f} sec")
print(f"Neural network test RMSE:  {nn_rmse:.2f} sec")
print(f"MSE improvement: {(1 - (nn_rmse / lin_rmse) ** 2) * 100:.1f}%")