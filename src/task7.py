import numpy as np
import torch

from task1 import X_cv_raw, y_cv_raw
from task2 import normalizer, loader, modeler
from task3 import trainer, K, fold_indices

depth_cv_rmses = {}
depth_val_curves = {}
for n_layers in [1, 2, 3]:
    fold_rmses = []
    fold_curves = []
    for fold in range(K):
        val_idx   = fold_indices[fold]
        train_idx = np.concatenate([fold_indices[j] for j in range(K) if j != fold])
        (X_tr_n, y_tr_n, X_v_n, y_v_n,
         _, _, ym, ys) = normalizer(
            X_cv_raw[train_idx], y_cv_raw[train_idx],
            X_cv_raw[val_idx],   y_cv_raw[val_idx],
        )
        loaded = loader(X_tr_n, y_tr_n)
        Xvt = torch.tensor(X_v_n, dtype=torch.float32)
        yvt = torch.tensor(y_v_n, dtype=torch.float32).unsqueeze(1)
        torch.manual_seed(fold)
        m = modeler(n_layers)
        _, vloss = trainer(m, loaded, Xvt, yvt)
        fold_curves.append(vloss)

        m.eval()
        with torch.no_grad():
            p = m(Xvt).squeeze().numpy() * ys + ym
        fold_rmses.append(np.sqrt(np.mean((y_cv_raw[val_idx] - p) ** 2)))
    mean_rmse = np.mean(fold_rmses)
    std_rmse  = np.std(fold_rmses)
    depth_cv_rmses[n_layers] = (mean_rmse, std_rmse)
    depth_val_curves[n_layers] = np.mean(fold_curves, axis=0)
    print(f"{n_layers} hidden layer(s): CV RMSE = {mean_rmse:.2f} +/- {std_rmse:.2f} sec")