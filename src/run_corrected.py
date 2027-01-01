"""
One seeded run on the corrected data split, with the results written to a JSON file.

usage: python src/run_corrected.py {defended|baseline|baseline_attacked} SEED OUT.json [keep_repeated_rows]

  defended            the defended system under attack
  baseline            the undefended system without attacks
  baseline_attacked   the undefended system under the same mix of attacks
  keep_repeated_rows  leaves the repeated rows in the training set, as before correction 13

The settings are the defaults of federated_learning.py and baseline_fl.py. To change them, set FL_CONFIG to a
JSON object with any of: softmax_output, dropout, local_epochs, local_lr, patience, max_rounds, clamp_adv,
exact_decryption, paper_adv_loss, min_accuracy, max_loss, max_backdoor_rate. The last six only affect the
defended system. EVAL_TEST=0 leaves out the test set, for tuning.
"""
import contextlib
import io
import json
import os
import random
import sys
import time
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from baseline_fl import baseline_federated_learning
from data_preprocessing import load_and_preprocess_data, split_data_among_clients
from evaluation import evaluate_model, predict_proba
from federated_learning import federated_learning_with_early_stopping
from model import CirrhosisPredictor
from performance import PerformanceMonitor

FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'liver_cirrhosis.csv')
MODES = ('defended', 'baseline', 'baseline_attacked')
MODEL_SETTINGS = ('softmax_output', 'dropout')
TRAINING_SETTINGS = ('local_epochs', 'local_lr', 'patience', 'max_rounds')
DEFENSE_SETTINGS = ('clamp_adv', 'exact_decryption', 'paper_adv_loss',
                    'min_accuracy', 'max_loss', 'max_backdoor_rate')

def run(mode, seed, config, keep_repeated_rows=False, evaluate_test=True):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess_data(FILE_PATH, keep_repeated_rows)
    clients = split_data_among_clients(X_train, y_train, 20)
    model_kwargs = {k: config[k] for k in MODEL_SETTINGS if k in config}
    settings = {k: config[k] for k in TRAINING_SETTINGS if k in config}
    model = CirrhosisPredictor(X_train.shape[1], **model_kwargs)
    results = {'mode': mode, 'seed': seed, 'config': config}
    start = time.time()

    with contextlib.redirect_stdout(io.StringIO()):
        if mode == 'defended':
            settings.update({k: config[k] for k in DEFENSE_SETTINGS if k in config})
            monitor = PerformanceMonitor()
            model, val_curve, attacked, _, scores, by_attack = federated_learning_with_early_stopping(
                model, clients, X_val, y_val, monitor=monitor, model_kwargs=model_kwargs, **settings)
            report = monitor.generate_report()
            s = report['security']
            results.update(
                rounds=len(val_curve), val_curve=val_curve, detection_rate=s['detection_rate'],
                fpr=s['false_positive_rate'], det_precision=s['precision'],
                det_accuracy=(s['tp'] + s['tn']) / (s['tp'] + s['fp'] + s['tn'] + s['fn']),
                tp=s['tp'], fp=s['fp'], tn=s['tn'], fn=s['fn'],
                det_auc=float(roc_auc_score(np.array(attacked), np.array(scores))),
                round_time=report['performance']['avg_round_latency'])
            for attack, records in by_attack.items():
                true, detected = np.array(records['true']), np.array(records['pred'])
                results['det_' + attack] = float((true & detected).sum() / max(true.sum(), 1))
                results['n_' + attack] = int(true.sum())
        else:
            model, rounds, round_time = baseline_federated_learning(
                model, clients, X_val, y_val, with_attacks=(mode == 'baseline_attacked'),
                model_kwargs=model_kwargs, **settings)
            results.update(rounds=rounds, round_time=round_time)

    # The results are those of the last round's model. The best validation round is recorded for comparison only.
    best_model = CirrhosisPredictor(X_train.shape[1], **model_kwargs)
    best_model.load_state_dict(model.best_round_state)
    results.update(val_accuracy=evaluate_model(model, X_val, y_val), best_round=model.best_round,
                   best_round_val_accuracy=evaluate_model(best_model, X_val, y_val))
    if not evaluate_test:
        return results

    probs = predict_proba(model, X_test).numpy()
    pred = probs.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test.numpy(), pred, average='weighted', zero_division=0)
    # Backdoor success: test rows of stages 1 and 2 that are predicted as stage 3 once the trigger is added
    triggered = predict_proba(model, X_test[y_test != 2] + 0.1).argmax(dim=1)
    results.update(
        test_accuracy=evaluate_model(model, X_test, y_test), precision=precision, recall=recall, f1=f1,
        test_auc_macro=float(roc_auc_score(y_test.numpy(), probs, multi_class='ovr')),
        test_pred=pred.tolist(), secs=time.time() - start,
        best_round_test_accuracy=evaluate_model(best_model, X_test, y_test),
        backdoor_success=(triggered == 2).float().mean().item())
    return results

def main():
    args = sys.argv[1:]
    if len(args) not in (3, 4) or args[0] not in MODES or args[3:] not in ([], ['keep_repeated_rows']):
        sys.exit(__doc__)
    config = json.loads(os.environ.get('FL_CONFIG', '{}'))
    unknown = set(config) - set(MODEL_SETTINGS + TRAINING_SETTINGS + DEFENSE_SETTINGS)
    if unknown:
        sys.exit(f'Unknown settings in FL_CONFIG: {", ".join(sorted(unknown))}')
    results = run(args[0], int(args[1]), config, keep_repeated_rows=len(args) == 4,
                  evaluate_test=os.environ.get('EVAL_TEST', '1') != '0')
    with open(args[2], 'w') as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))

if __name__ == "__main__":
    main()
