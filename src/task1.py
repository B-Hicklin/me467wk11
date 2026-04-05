import numpy as np

data = np.load("picking_time_data.npz")
X_all, y_all = data["X"], data["y"]
#20/80 test/train split
n = len(X_all)
idx = np.random.default_rng(0).permutation(n)
n_test = int(0.2 * n)
X_test_raw  = X_all[idx[:n_test]]
y_test_raw  = y_all[idx[:n_test]]
X_cv_raw    = X_all[idx[n_test:]]
y_cv_raw    = y_all[idx[n_test:]]
print(f"Test: {len(X_test_raw)} examples")
print(f"Train: {len(X_cv_raw)} examples")