# Corrections

This repository holds the code for *Enhancing Federated Learning Security with a Defense Framework Against Adversarial Attacks in Privacy-Sensitive Healthcare Applications* (IJACSA 16(5), 2025, [doi:10.14569/IJACSA.2025.0160501](https://doi.org/10.14569/IJACSA.2025.0160501)). The original code had errors in the attack simulation, the defense and the evaluation. This page lists them, what the code does now, and how the results change. The code before the corrections is commit [`bee815c`](https://github.com/fkayensu/liver-cirrhosis-stage-predictor-federated-learning/tree/bee815c).

## Errors corrected

| | In the original code | Now |
|---|---|---|
| 1 | **The server could read which updates were attacks.** Each simulated attack added its label to the update, and the server's anomaly score used the label for backdoor and man-in-the-middle attacks. | Labels never reach the server. They are used only to count detections. |
| 2 | **The man-in-the-middle attack changed nothing.** It skipped encrypted updates, so its label was the main thing that gave it away. | It adds noise (standard deviation 2) to every value of the update. |
| 3 | **False positives were undercounted.** Honest clients that failed their own local checks were left out. | Every rejected honest client counts. |
| 4 | **Rollback restored nothing.** The saved best model was a reference to the current one. Rounds with a rollback were also left out of the attack-specific metrics and of the early stopping check. | The server keeps a copy of the best model, and these rounds count like any other. |
| 5 | **The test set influenced training.** It decided when to roll back and when to stop. | A separate validation set does this. The test set is used only on trained models. |
| 6 | **Test rows were in the training set.** 61% of the rows in the dataset repeat an earlier row, and 71% of the test rows had an exact copy in the training set. | Identical rows stay in the same set, and repeated rows are removed from the validation and test sets. Scaling is fitted on the training set only. |
| 7 | **Softmax was applied twice,** in the model and again in the loss. | The model returns logits. |
| 8 | **Adversarial examples lost their negative values.** They were clipped to the range 0 to 1, but the inputs are standardized. | No clipping. |
| 9 | **Adversarial training added a leftover gradient,** from the step that creates the adversarial examples. | The loss is half clean and half adversarial, as intended. |
| 10 | **Decryption did not recover the update.** It left a random error (standard deviation 0.014) on every value. | It recovers the update. |
| 11 | **Dropout was 30%.** The paper states 10%. | 10%. |
| 12 | **The undefended system was missing,** and it had only been tested without attacks. | `src/baseline_fl.py` runs it with and without attacks. |

`tests/test_corrections.py` tests corrections 1 to 10.

The paper describes three of these the way the original code had them: early stopping on the test set (5), the softmax output layer (7) and the clipping of the adversarial examples (8, line 7 of Algorithm 4).

The simulated encryption now works on whole arrays instead of one value at a time. Rounds are much shorter as a result, so the round times in the paper no longer apply.

## Training settings changed

These were not errors. They were changed to train the same method better.

| | Original code | Now |
|---|---|---|
| Training ends | After 5 rounds without improvement (undefended system: 7), or after 100 rounds | After 300 rounds |
| Local epochs per round | 30 | 10 |
| Learning rate | 0.001 | 0.003 |

Apart from these settings and the corrections above, the network, the aggregation, the attacks, the gradient clipping and noise, and all detection thresholds are those of the original code.

**How they were chosen.** Settings were compared on the validation set and by cross-validation on nine folds of the training and validation rows. The test set was not used for tuning, but it was not used just once either: six versions of this method were run on it, and the last choice, between 10 and 30 local epochs, came after a version of each had been. `results/corrected/runs.csv` has the results of all of them.

## Results

Mean ± standard deviation over five random seeds, on 964 test rows without an exact copy in the training set.

| | Paper | Errors corrected, original training settings | This version |
|---|---|---|---|
| **Defended system, under attack** |  |  |  |
| Accuracy | 86.0% | 74.8% ± 0.2 | 78.2% ± 0.7 |
| Precision | 0.859 | 0.749 ± 0.003 | 0.783 ± 0.007 |
| Recall | 0.860 | 0.748 ± 0.002 | 0.782 ± 0.007 |
| F1 | 0.860 | 0.749 ± 0.002 | 0.782 ± 0.007 |
| AUC | 0.93 to 0.94 | 0.900 ± 0.007 | 0.920 ± 0.004 |
| All attacks detected | 84.3% | 91.3% ± 4.4 | 90.7% ± 1.4 |
| Data poisoning attacks detected | not reported | 92.7% ± 7.2 | 83.2% ± 1.7 |
| Model poisoning attacks detected | not reported | 84.7% ± 11.6 | 90.8% ± 2.7 |
| Backdoor attacks detected | not reported | 100.0% | 100.0% |
| Man-in-the-middle attacks detected | not reported | 86.4% ± 7.0 | 89.0% ± 2.5 |
| Honest clients rejected by mistake (false positive rate) | 0.15% | 2.2% ± 1.2 | 0.7% ± 0.4 |
| Detection precision | 99.3% | 91.6% ± 4.5 | 96.9% ± 1.6 |
| Detection accuracy | 96.6% | 96.4% ± 1.7 | 97.6% ± 0.3 |
| Detection AUC | 0.96 | 0.984 ± 0.010 | 0.973 ± 0.005 |
| **Undefended system, without attacks** |  |  |  |
| Accuracy | 90.1% | 76.6% ± 0.8 | 78.9% ± 0.5 |
| F1 | 0.901 | 0.766 ± 0.008 | 0.788 ± 0.005 |
| AUC | 0.95 to 0.96 | 0.910 ± 0.004 | 0.912 ± 0.004 |
| **Undefended system, under attack** |  |  |  |
| Accuracy | not tested | 46.8% ± 6.1 | 33.2% ± 2.7 |
| F1 | not tested | 0.458 ± 0.078 | 0.167 ± 0.023 |

- **Original training settings** means that every error above is corrected and the training settings are those of the original code. **This version** also has the changed settings.
- The undefended system under attack fails completely when it trains for 300 rounds: the final model predicts the same stage for practically every row. Its best round, within the first 12, reaches 61%. With the original training settings it stops after 9 to 12 rounds.
- With the paper's 30 local epochs (learning rate 0.001, 200 rounds), the defended system has an accuracy of 76.8% ± 1.1. It detects 94.0% ± 1.5 of the attacks and rejects 2.6% ± 1.0 of the honest clients.

`results/corrected/runs.csv` has one row per run. Its `version` column says which code and settings were used:

| `version` | Code and settings | `FL_CONFIG` to repeat it |
|---|---|---|
| `this_version` | All errors corrected, new training settings | none |
| `original_training_settings` | All errors corrected, original training settings | `{"local_epochs": 30, "local_lr": 0.001, "patience": 5, "max_rounds": 100}` |
| `30_local_epochs` | All errors corrected, 30 local epochs with learning rate 0.001, 200 rounds (defended system only) | `{"local_epochs": 30, "local_lr": 0.001, "max_rounds": 200}` |
| `100_rounds` | This version, stopped after 100 rounds (defended system only) | `{"max_rounds": 100}` |
| `errors_1_to_8_corrected` | Errors 9 to 11 still in the code, an earlier choice of training settings | `{"dropout": 0.3, "exact_decryption": false, "paper_adv_loss": false, "patience": 15, "max_rounds": 100}` |
| `errors_1_to_6_corrected` | Errors 7 to 11 still in the code, original training settings | `{"softmax_output": true, "clamp_adv": true, "dropout": 0.3, "exact_decryption": false, "paper_adv_loss": false, "local_epochs": 30, "local_lr": 0.001, "patience": 5, "max_rounds": 100}` |

For example:

```bash
FL_CONFIG='{"max_rounds": 100}' python src/run_corrected.py defended 1 defended_1.json
```

The `patience` in the table is that of the defended system. For the undefended systems with original training settings it was 7.

The defended runs of the last two versions do not repeat exactly (checked with seed 3), probably because they were made on a different processor. The settings in the table are not the reason: on the same processor, the code that made these runs and this code give the same results. For `errors_1_to_8_corrected`, the repeat gave an accuracy of 74.5% instead of 73.2%, which is within the spread between seeds. All other runs that were repeated with this code and the software versions named in the README gave the same results to the last digit.

## Limitations that remain

- **The test patients are not new.** The 25,000 rows were generated from the records of 418 patients, and all patients in the test set also have rows in the training set. `python src/check_patient_overlap.py` shows this. The accuracy is therefore no estimate of performance on new patients.
- **The training set still has repeated rows.** If they are removed as well (option `dedup_train`), 74% of the honest clients are rejected, because the thresholds of the clients' own checks only suit data with repeated rows. Accuracy on the validation set then ends at about 75% instead of 78% (one run of 300 rounds).
- **Detection is specific to the simulated attacks.** Every backdoor attack is caught by the client's data check, because the trigger shifts yes/no columns in which that check allows no change. Data poisoning is caught by the client's model check. Both checks run on the client, so a real attacker could skip them.
- **The server detects only added noise.** Its anomaly score has a robust z-score term, but the median z-score of an update is always 1. What separates updates is the variance of their values. With five clients or fewer, the server never rejects any.
- **There is no privacy guarantee.** The encryption is a simulation that adds a little noise, and no privacy budget (ε) has been calculated for the noise added to the gradients.
