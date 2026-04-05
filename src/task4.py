import numpy as np
import torch

from task1 import X_cv_raw, y_cv_raw, X_test_raw, y_test_raw
from task2 import normalizer, loader, modeler
from task3 import trainer

(X_cv_n, y_cv_n, X_test_n, y_test_n,
 X_mean, X_std, y_mean, y_std) = normalizer(
    X_cv_raw, y_cv_raw, X_test_raw, y_test_raw,)

full_loader = loader(X_cv_n, y_cv_n)
X_test_t = torch.tensor(X_test_n, dtype=torch.float32)
y_test_t = torch.tensor(y_test_n, dtype=torch.float32).unsqueeze(1)
torch.manual_seed(0)
final_model = modeler(n_hidden_layers=3)
train_losses, test_losses = trainer(
    final_model, full_loader, X_test_t, y_test_t,
)

final_model.eval()
with torch.no_grad():
    test_pred_norm = final_model(X_test_t).squeeze().numpy()
test_pred_orig = test_pred_norm * y_std + y_mean
nn_rmse = np.sqrt(np.mean((y_test_raw - test_pred_orig) ** 2))
print(f"Final test RMSE (neural network): {nn_rmse:.2f} sec")