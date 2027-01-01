import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch

def preprocess_data(data):
    """Encode features and labels. Scaling is done later, fitted on the training split only."""
    data = data.dropna().reset_index(drop=True)
    target_column = 'Stage'

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Encode target labels (1, 2, 3) to (0, 1, 2) - PyTorch's CrossEntropyLoss expects class labels to start from 0
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)

    X = pd.get_dummies(X, drop_first=True).astype(float)
    return X, y

def split_data_among_clients(X, y, num_clients):
    client_data = []
    data_per_client = len(X) // num_clients
    for i in range(num_clients):
        start_idx = i * data_per_client
        end_idx = (i + 1) * data_per_client if i != num_clients - 1 else len(X)
        client_data.append((X[start_idx:end_idx], y[start_idx:end_idx]))
    return client_data

def split_rows(X, y, val_size=0.1, test_size=0.1, random_state=42, keep_repeated_rows=False):
    """
    Row numbers of the training, validation and test sets.

    Corrections 5, 6 and 13: 15,361 of the 25,000 rows in the Kaggle dataset repeat an earlier row, so a random split
    of the rows leaves most test rows with an exact copy in training. Here
      - rows with identical features always end up in the same set, so no validation or test row was seen in
        training;
      - repeated rows are removed from all three sets. keep_repeated_rows=True leaves them in the training set,
        as before correction 13;
      - the server gets a separate validation set for rollback and early stopping, so that the test set is not used
        during training.
    The rows of one patient can still be in more than one set: see the warning in the README and
    check_patient_overlap.py.
    """
    groups = pd.util.hash_pandas_object(X, index=False).values
    row_hash = pd.util.hash_pandas_object(pd.concat([X, pd.Series(y, name='y')], axis=1), index=False).values

    idx = np.arange(len(X))
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    trval_idx, test_idx = next(outer.split(idx, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=random_state)
    tr_rel, val_rel = next(inner.split(trval_idx, y[trval_idx], groups[trval_idx]))
    train_idx, val_idx = trval_idx[tr_rel], trval_idx[val_rel]

    def unique(ix):
        _, first = np.unique(row_hash[ix], return_index=True)
        return ix[np.sort(first)]
    val_idx, test_idx = unique(val_idx), unique(test_idx)
    if not keep_repeated_rows:
        train_idx = unique(train_idx)
    return train_idx, val_idx, test_idx

def load_and_preprocess_data(file_path, keep_repeated_rows=False):
    """
    Load the data, split it (see split_rows) and scale it. The scaler is fitted on the training set only.

    Returns: X_train, y_train, X_val, y_val, X_test, y_test as tensors.
    """
    data = pd.read_csv(file_path)
    X, y = preprocess_data(data)
    train_idx, val_idx, test_idx = split_rows(X, y, keep_repeated_rows=keep_repeated_rows)

    scaler = StandardScaler().fit(X.values[train_idx])
    tensors = []
    for ix in (train_idx, val_idx, test_idx):
        tensors.append(torch.tensor(scaler.transform(X.values[ix]), dtype=torch.float32))
        tensors.append(torch.tensor(y[ix], dtype=torch.long))
    return tuple(tensors)
