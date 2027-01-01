"""
One test for each correction listed in CORRECTIONS.md.

usage: python -m unittest discover tests
"""
import contextlib
import copy
import io
import os
import sys
import unittest
from unittest import mock
import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
import clients_defense
import federated_learning
from attack_simulation import mitm_attack
from data_preprocessing import load_and_preprocess_data
from encryption import EncryptionSimulator, encrypt_vector, decrypt_vector
from model import CirrhosisPredictor
from performance import PerformanceMonitor
from server_defense import FederatedDefender

FEATURES = 20

def random_data(rows, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, FEATURES, generator=generator), torch.randint(0, 3, (rows,), generator=generator)

def run_federated_learning(attacks, data_ok=True, model_ok=True, **settings):
    """Run the training loop without the training itself, with the given attack on each client in every round."""
    monitor = PerformanceMonitor()
    clients = [random_data(50, seed=i) for i in range(len(attacks))]
    n_rounds = settings.setdefault('max_rounds', 1)
    with mock.patch('federated_learning.client_local_train', lambda model, **_: model.state_dict()), \
            mock.patch('federated_learning.enhanced_local_data_validation', lambda *_, **__: data_ok), \
            mock.patch('federated_learning.enhanced_local_model_validation', lambda *_, **__: model_ok), \
            mock.patch('numpy.random.choice', side_effect=list(attacks) * n_rounds), \
            contextlib.redirect_stdout(io.StringIO()):
        result = federated_learning.federated_learning_with_early_stopping(
            CirrhosisPredictor(FEATURES), clients, *random_data(100, seed=99), monitor=monitor, **settings)
    return result, monitor.generate_report()['security']

class TestCorrections(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        torch.manual_seed(0)

    def test_server_receives_no_attack_labels(self):
        analyze, received = FederatedDefender.analyze_models, []
        def spy(self, client_models, *args):
            received.extend(client_models)
            return analyze(self, client_models, *args)
        with mock.patch.object(FederatedDefender, 'analyze_models', spy):
            run_federated_learning(['none', 'data_poisoning', 'model_poisoning', 'backdoor', 'mitm', 'none'])
        self.assertEqual(len(received), 6)
        for update in received:
            self.assertEqual(set(update), set(CirrhosisPredictor(FEATURES).state_dict()))

    def test_man_in_the_middle_changes_every_value(self):
        encryption = EncryptionSimulator()
        update = {k: encrypt_vector(encryption, v.flatten()) for k, v in CirrhosisPredictor(FEATURES).state_dict().items()}
        tampered = mitm_attack(update)
        change = np.concatenate([np.asarray(tampered[k], dtype=float) - np.asarray(update[k], dtype=float) for k in update])
        self.assertTrue(np.all(change != 0))
        self.assertAlmostEqual(change.std(), 2.0, delta=0.05)

    def test_rejected_honest_clients_are_false_positives(self):
        for check in ({'data_ok': False}, {'model_ok': False}):
            _, security = run_federated_learning(['none'] * 5 + ['data_poisoning'], **check)
            self.assertEqual([security[k] for k in ('tp', 'fp', 'tn', 'fn')], [1, 5, 0, 0])

    def test_rollback_restores_the_best_model(self):
        X, _ = random_data(200)
        model = CirrhosisPredictor(FEATURES).eval()
        defender = FederatedDefender(EncryptionSimulator(), validation_data=(X, model(X).argmax(dim=1)))
        best = copy.deepcopy(model.state_dict())
        for _ in range(3):
            self.assertTrue(defender.verify_global_model(model))
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p))
        self.assertFalse(defender.verify_global_model(model))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, best[name]), name)

    def test_rollback_rounds_count_for_metrics_and_early_stopping(self):
        with mock.patch.object(FederatedDefender, 'verify_global_model', lambda self, model: False), \
                mock.patch.object(FederatedDefender, 'secure_aggregate', lambda self, model, *_: model):
            result, _ = run_federated_learning(['none'] * 6, max_rounds=10, patience=3)
        accuracies, attacked = result[1], result[2]
        self.assertEqual(len(accuracies), 4)  # the first round, then 3 without improvement
        self.assertEqual(len(attacked), 4 * 6)

    def test_no_row_is_in_two_sets(self):
        X_train, _, X_val, _, X_test, _ = load_and_preprocess_data(os.path.join(ROOT, 'data', 'liver_cirrhosis.csv'))
        train, val, test = ({tuple(row) for row in X.tolist()} for X in (X_train, X_val, X_test))
        self.assertFalse(train & test or train & val or val & test)

    def test_no_set_has_repeated_rows(self):
        splits = load_and_preprocess_data(os.path.join(ROOT, 'data', 'liver_cirrhosis.csv'))
        for X, y in (splits[0:2], splits[2:4], splits[4:6]):
            self.assertFalse(pd.DataFrame(X.numpy()).assign(stage=y.numpy()).duplicated().any())

    def test_model_applies_no_softmax(self):
        self.assertIsInstance(CirrhosisPredictor(FEATURES).fc[-1], torch.nn.Linear)

    def test_decryption_recovers_the_update(self):
        encryption, values = EncryptionSimulator(), np.random.randn(1000)
        encrypted = encrypt_vector(encryption, values)
        self.assertGreater(np.abs(encrypted - values).max(), 0.01)
        np.testing.assert_allclose(decrypt_vector(encryption, encrypted), values, atol=1e-12)

    def test_adversarial_examples_stay_near_the_input(self):
        X, y = random_data(32)
        adversarial = clients_defense.generate_adversarial_examples(
            CirrhosisPredictor(FEATURES), torch.nn.CrossEntropyLoss(), X, y, epsilon=0.1)
        self.assertLessEqual((adversarial - X).abs().max().item(), 0.1 + 1e-6)

    def test_adversarial_training_uses_half_clean_and_half_adversarial_loss(self):
        X, y = random_data(64)
        model, loss = CirrhosisPredictor(FEATURES, dropout=0.0), torch.nn.CrossEntropyLoss()
        adversarial = clients_defense.generate_adversarial_examples(model, loss, X[:32], y[:32])
        model.zero_grad()
        (0.5 * loss(model(X), y) + 0.5 * loss(model(adversarial), y[:32])).backward()
        expected = [p.grad.clone() for p in model.parameters()]

        used = []
        def step(optimizer, *_, **__):
            used.extend(p.grad.clone() for group in optimizer.param_groups for p in group['params'])
        in_order = lambda dataset, batch_size, shuffle: torch.utils.data.dataloader.DataLoader(dataset, batch_size)
        with mock.patch('torch.optim.AdamW.step', step), mock.patch('torch.utils.data.DataLoader', in_order):
            clients_defense.client_local_train(model, (X, y), epochs=1, enable_adv=True)
        self.assertEqual(len(used), len(expected))
        for gradient, want in zip(used, expected):
            self.assertTrue(torch.allclose(gradient, want, atol=1e-6))

    def test_model_check_accepts_honest_clients_that_the_old_thresholds_reject(self):
        # A network that predicts stage 3 if the first feature is positive, and stage 1 otherwise
        model = CirrhosisPredictor(FEATURES)
        layers = [layer for layer in model.fc if isinstance(layer, torch.nn.Linear)]
        with torch.no_grad():
            for layer in layers:
                layer.weight.zero_()
                layer.bias.zero_()
                layer.weight[0, 0] = 1
            layers[-1].weight[:, 0] = torch.tensor([0.0, 0.0, 2.0])
            layers[-1].bias[0] = 1
        # On the 20 rows that a client checks its model on, the accuracy is 0.50 and the loss 0.97. The network
        # predicts 0.55 of them as stage 3.
        X = torch.zeros(100, FEATURES)
        X[:, 0] = torch.tensor([1.0] * 11 + [-1.0] * 9).repeat(5)
        y = torch.tensor([2] * 5 + [0] * 6 + [0] * 5 + [1] * 4).repeat(5)

        for old_threshold, rejected in (({}, 0), ({'min_accuracy': 0.58}, 6), ({'max_loss': 0.96}, 6),
                                        ({'max_backdoor_rate': 0.5}, 6)):
            monitor = PerformanceMonitor()
            with mock.patch('federated_learning.client_local_train', lambda model, **_: model.state_dict()), \
                    mock.patch('numpy.random.choice', return_value='none'), \
                    contextlib.redirect_stdout(io.StringIO()):
                federated_learning.federated_learning_with_early_stopping(
                    copy.deepcopy(model), [(X, y)] * 6, X, y, monitor=monitor, max_rounds=1, **old_threshold)
            self.assertEqual(monitor.generate_report()['security']['fp'], rejected, old_threshold)

if __name__ == '__main__':
    unittest.main()
