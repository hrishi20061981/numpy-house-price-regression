"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
import numpy as np
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    X = np.array(X)
    for i in range(X.shape[1]):
        col = X[:,i]
        if np.isnan(col).all():
            col.fill(0)
        elif np.isnan(col).any():
            col[np.isnan(col)] = np.nanmean(col)
    return X

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    X = np.asarray(X)
    q1 = np.percentile(X,25,axis = 0)
    q2 = np.percentile(X,75,axis = 0)
    iqr = q2-q1
    lower = q1 - iqr*k
    upper = q2 + iqr*k
    return lower,upper

# Step 3 - clip_columns
import numpy as np


def clip_columns(X, lower, upper):
  X_arr = np.asarray(X)
  low_arr = np.asarray(lower)
  high_arr = np.asarray(upper)
  return np.clip(X_arr, low_arr, high_arr)

# Step 4 - make_ratio_feature
import numpy as np
def make_ratio_feature(numerator, denominator, eps=1e-8):
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    return num / (den + eps)

# Step 5 - append_column
import numpy as np


def append_column(X, col):
    X_arr = np.asarray(X, dtype=float)
    col_arr = np.asarray(col, dtype=float).reshape(-1, 1)  # shape (N,) -> (N, 1)
    return np.concatenate((X_arr, col_arr), axis=1)

# Step 6 - one_hot_encode
import numpy as np


def one_hot_encode(labels):
    labels_arr = np.asarray(labels)
    unique_vals, inverse_indices = np.unique(labels_arr, return_inverse=True)
    return np.eye(len(unique_vals), dtype=float)[inverse_indices]

# Step 7 - fit_standardizer
import numpy as np
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    X = np.asarray(X)
    mean = np.mean(X,axis = 0)
    std = np.std(X,axis = 0)
    std[std == 0.0] = 1.0
    return mean,std

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    X = np.asarray(X)
    X = (X-mean)/std
    return X

# Step 9 - add_bias_column
import numpy as np


def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    X = np.asarray(X)
    ones = np.ones((X.shape[0],1),dtype=X.dtype)
    return np.concatenate((ones,X),axis = 1)

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.RandomState(seed)
    return rng.permutation(n_samples)

# Step 11 - partition_indices
import numpy as np


def partition_indices(indices, train_ratio, val_ratio):
    indices =  np.asarray(indices)
    n = len(indices)
    n_train = int(np.floor(n*train_ratio))
    n_val = int(np.floor(n*val_ratio))
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]
    return train_idx,val_idx,test_idx

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    X = np.asarray(X)
    y = np.asarray(y)
    indices = np.asarray(indices)
    return X[indices],y[indices]

# Step 13 - ols_fit
def ols_fit(X, y):
    theta = np.linalg.lstsq(X, y, rcond=None)[0]
    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    X = np.asarray(X)
    theta = np.asarray(theta)
    return X@theta

# Step 15 - mean_absolute_error
import numpy as np
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions\
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_pred-y_true)))

# Step 16 - root_mean_squared_error
import numpy as np
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean(np.square(y_true-y_pred))))

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.mean(np.square(y_true-y_pred))
    ss_tot = np.mean(np.square(y_true-np.mean(y_pred)))
    return 0.0 if ss_tot == 0 else (1-ss_res/ss_tot)

# Step 18 - residual_summary
import numpy as np


def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    r = y_true - y_pred

    return {
        "mean": float(np.mean(r)),
        "std": float(np.std(r)),
        "median_abs": float(np.median(np.abs(r))),
    }

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    X = impute_nan_with_mean(X)
    lower,upper = compute_iqr_bounds(X,iqr_k)
    return clip_columns(X,lower,upper)

# Step 20 - assemble_feature_matrix
import numpy as np


def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    X_num = np.asarray(X_num)
    numerator = X_num[:,ratio_num_idx]
    denominator = X_num[:,ratio_den_idx]
    ratio_colm = make_ratio_feature(numerator,denominator,eps = 1e-08)
    table = append_column(X_num,ratio_colm)
    if cat_labels is not None:
        cat_block = one_hot_encode(cat_labels)
        table = np.hstack((table,cat_block))
    return table

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    indices = make_shuffled_indices(len(X), seed)

    train_idx, val_idx, test_idx = partition_indices(
        indices, train_ratio, val_ratio
    )

    X_train, y_train = subset_xy(X, y, train_idx)
    X_val, y_val = subset_xy(X, y, val_idx)
    X_test, y_test = subset_xy(X, y, test_idx)

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # 1. Fit standardizer using training data only
    mean, std = fit_standardizer(splits["X_train"])

    # 2. Create dictionary with all original keys
    std_splits = {}

    # 3. Standardize X splits and add bias column
    for key in ["X_train", "X_val", "X_test"]:
        X_scaled = apply_standardizer(splits[key], mean, std)
        std_splits[key] = add_bias_column(X_scaled)

    # 4. Keep y splits unchanged
    for key in ["y_train", "y_val", "y_test"]:
        std_splits[key] = splits[key]

    return std_splits, mean, std

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r_squared(y_true, y_pred)
    res_summary = residual_summary(y_true, y_pred)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "residual_summary": res_summary,
    }

# Step 24 - house_price_pipeline
def house_price_pipeline(
    X, y, ratio_num_idx, ratio_den_idx, cat_labels=None,
    train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5
):
    # 1. Clean numerical features
    X_clean = prepare_cleaned_features(X, iqr_k)

    # 2. Feature engineering (ratio + optional one-hot encoding)
    X_features = assemble_feature_matrix(
        X_clean, ratio_num_idx, ratio_den_idx, cat_labels
    )

    # 3. Split into train, validation and test
    splits = make_train_val_test(
        X_features, y, train_ratio, val_ratio, seed
    )

    # 4. Standardize features and add bias column
    std_splits, mean, std = standardize_and_add_bias(splits)

    # 5. Fit linear regression using training data
    theta = ols_fit(
        std_splits["X_train"],
        std_splits["y_train"]
    )

    # 6. Predict validation and test targets
    y_val_pred = ols_predict(std_splits["X_val"], theta)
    y_test_pred = ols_predict(std_splits["X_test"], theta)

    # 7. Evaluate both predictions
    val_metrics = evaluate_predictions(
        std_splits["y_val"], y_val_pred
    )

    test_metrics = evaluate_predictions(
        std_splits["y_test"], y_test_pred
    )

    return {
        "theta": theta,
        "y_test": std_splits["y_test"],
        "y_test_pred": y_test_pred,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics
    }

