"""
Undefended baseline: plain weighted FedAvg, as in commit 6eb8324 (17 Feb 2025), the last version
before the defenses were added. The repository had no baseline after that, so its results could not
be reproduced. Attacks can be switched on, with the same attack mix as in the defended system, so
that the two can be compared under attack.
"""
import copy
import time
from collections import deque
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from model import CirrhosisPredictor
from evaluation import evaluate_model
from attack_simulation import data_poisoning_attack, model_poisoning_attack, backdoor_attack, mitm_attack

def train_local_model(model, data, epochs=10, lr=0.003):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    model.train()
    X, y = data
    loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)
    for epoch in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
    return model.state_dict()

def aggregate_models(global_model, client_models, client_data_sizes):
    global_state_dict = global_model.state_dict()
    total_data = sum(client_data_sizes)
    for key in global_state_dict.keys():
        weighted_sum = torch.zeros_like(global_state_dict[key])
        for client_model, data_size in zip(client_models, client_data_sizes):
            weighted_sum += (data_size / total_data) * client_model[key]
        global_state_dict[key] = weighted_sum
    global_model.load_state_dict(global_state_dict)

def baseline_federated_learning(global_model, client_data, X_val, y_val, with_attacks=False,
                                patience=None, min_delta=0.001, max_rounds=300,
                                local_epochs=10, local_lr=0.003, model_kwargs=None):
    """
    The defaults are the corrected settings; commit 6eb8324 used patience=7, max_rounds=100, local_epochs=30
    and local_lr=0.001. patience=None trains for all max_rounds; otherwise early stopping uses the validation
    set, where that commit used the test set. The best validation round is kept for reference, as in
    federated_learning.py.

    Returns the model of the last round, the number of rounds and the mean time per round in seconds.
    """
    best_accuracy, rounds_without_improvement = 0, 0
    accuracy_history = deque(maxlen=patience)
    best_state, best_state_acc, best_round = None, -1.0, 0
    trigger_pattern = torch.ones_like(X_val[0]) * 0.1
    round_times = []
    for rnd in range(max_rounds):
        t0 = time.time()
        client_models, client_data_sizes = [], []
        for client_X, client_y in client_data:
            attack_type = 'none'
            if with_attacks:
                attack_type = np.random.choice(['none', 'data_poisoning', 'model_poisoning', 'backdoor', 'mitm'],
                                               p=[0.8, 0.05, 0.05, 0.05, 0.05])
            if attack_type == 'data_poisoning':
                client_X, client_y, _ = data_poisoning_attack(client_X, client_y)
            elif attack_type == 'backdoor':
                client_X, client_y, _ = backdoor_attack(client_X, client_y, trigger_pattern, target_label=2)
            local_model = CirrhosisPredictor(global_model.fc[0].in_features, **(model_kwargs or {}))
            local_model.load_state_dict(global_model.state_dict())
            state = train_local_model(local_model, (client_X, client_y), epochs=local_epochs, lr=local_lr)
            if attack_type == 'model_poisoning':
                state = model_poisoning_attack(state)
            elif attack_type == 'mitm':
                state = mitm_attack(state)
            client_models.append(state)
            client_data_sizes.append(len(client_X))
        aggregate_models(global_model, client_models, client_data_sizes)
        round_times.append(time.time() - t0)
        val_accuracy = evaluate_model(global_model, X_val, y_val)
        print(f"Round {rnd + 1}, Validation Accuracy: {val_accuracy:.4f}")
        accuracy_history.append(val_accuracy)
        if val_accuracy > best_state_acc:
            best_state, best_state_acc, best_round = copy.deepcopy(global_model.state_dict()), val_accuracy, rnd + 1
        if val_accuracy > best_accuracy + min_delta:
            best_accuracy, rounds_without_improvement = val_accuracy, 0
        else:
            rounds_without_improvement += 1
        if patience is None:
            continue
        if rounds_without_improvement >= patience:
            break
        if len(accuracy_history) == patience and max(accuracy_history) - min(accuracy_history) < min_delta:
            break
    global_model.best_round, global_model.best_round_state = best_round, best_state
    return global_model, rnd + 1, float(np.mean(round_times))
