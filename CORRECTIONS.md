# Corrections

This repository holds the code for *Enhancing Federated Learning Security with a Defense Framework Against Adversarial Attacks in Privacy-Sensitive Healthcare Applications* (IJACSA 16(5), 2025, [doi:10.14569/IJACSA.2025.0160501](https://doi.org/10.14569/IJACSA.2025.0160501)). This version corrects errors in the attack simulation, the defense and the evaluation. This page lists each correction, what the code does now, and how the results change. The code before the corrections is commit [`bee815c`](https://github.com/fkayensu/liver-cirrhosis-stage-predictor-federated-learning/tree/bee815c).

## Corrections

| | Before | Now |
|---|---|---|
| 1 | **Attack labels reached the server.** Each simulated attack added its label to the update, and the server's anomaly score used the label for backdoor and man-in-the-middle attacks. | Labels never reach the server. They are used only to count detections. |
| 2 | **The man-in-the-middle attack left updates unchanged.** It skipped encrypted updates, so it was detected mainly by its label. | It adds noise (standard deviation 2) to every value of the update. |
| 3 | **False positives were undercounted.** Honest clients that failed their own local checks were not counted. | Every rejected honest client counts. |
| 4 | **Rollback had no effect.** The saved best model was a reference to the current one. Rounds with a rollback were also left out of the attack-specific metrics and of the early stopping check. | The server keeps a copy of the best model, and these rounds count like any other. |
| 5 | **The test set was also used during training,** to decide when to roll back and when to stop. | A separate validation set does this. The test set is used only on trained models. |
| 6 | **Test rows had copies in the training set.** In the Kaggle dataset, 15,361 of the 25,000 rows repeat an earlier row. After a random split, 71% of the test rows had an exact copy in the training set. | Identical rows stay in the same set, and repeated rows are removed from the validation and test sets. Scaling is fitted on the training set only. |
| 7 | **Softmax was applied twice,** in the model and again in the loss. | The model returns logits. |
| 8 | **Adversarial examples lost their negative values.** They were clipped to the range 0 to 1, but the inputs are standardized. | No clipping. |
| 9 | **Adversarial training added a leftover gradient,** from the step that creates the adversarial examples. | The loss is half clean and half adversarial, as intended. |
| 10 | **Decryption left a small random error** (standard deviation 0.014) on every value of the update. | It recovers the update. |
| 11 | **Dropout was 30%.** The paper states 10%. | 10%. |
| 12 | **The undefended system was not in the repository,** and it had been tested without attacks only. | `src/baseline_fl.py` runs it with and without attacks. |

`tests/test_corrections.py` tests corrections 1 to 10.

Three of these steps are described in the paper as they were before: early stopping on the test set (5), the softmax output layer (7) and the clipping of the adversarial examples (8, line 7 of Algorithm 4).

The simulated encryption now works on whole arrays instead of one value at a time. Rounds are much shorter as a result, so the round times in the paper no longer apply.

## Training settings

The training settings are the same as before: 30 local epochs per round and a learning rate of 0.001. Training stops after 5 rounds without improvement (undefended system: 7), or after 100 rounds. The network, the aggregation, the attacks, the gradient clipping and noise, and all detection thresholds are also the same, apart from the corrections above.

## Corrected results

These results replace those in the paper. They are means ± standard deviations over five random seeds, on 964 test rows without an exact copy in the training set.

| | Paper | Corrected |
|---|---|---|
| **Defended system, under attack** |  |  |
| Accuracy | 86.0% | 74.8% ± 0.2 |
| Precision | 0.859 | 0.749 ± 0.003 |
| Recall | 0.860 | 0.748 ± 0.002 |
| F1 | 0.860 | 0.749 ± 0.002 |
| AUC | 0.93 to 0.94 | 0.900 ± 0.007 |
| All attacks detected | 84.3% | 91.3% ± 4.4 |
| Data poisoning attacks detected | not reported | 92.7% ± 7.2 |
| Model poisoning attacks detected | not reported | 84.7% ± 11.6 |
| Backdoor attacks detected | not reported | 100.0% |
| Man-in-the-middle attacks detected | not reported | 86.4% ± 7.0 |
| Honest clients rejected by mistake (false positive rate) | 0.15% | 2.2% ± 1.2 |
| Detection precision | 99.3% | 91.6% ± 4.5 |
| Detection accuracy | 96.6% | 96.4% ± 1.7 |
| Detection AUC | 0.96 | 0.984 ± 0.010 |
| **Undefended system, without attacks** |  |  |
| Accuracy | 90.1% | 76.6% ± 0.8 |
| F1 | 0.901 | 0.766 ± 0.008 |
| AUC | 0.95 to 0.96 | 0.910 ± 0.004 |
| **Undefended system, under attack** |  |  |
| Accuracy | not tested | 46.8% ± 6.1 |
| F1 | not tested | 0.458 ± 0.078 |

- Training of the defended system stopped after 20 to 43 rounds. The undefended system stopped after 19 to 37 rounds without attacks, and after 9 to 12 rounds under attack.
- Under attack, the undefended system is at its best after 2 to 5 rounds, with a test accuracy of 58.8% ± 5.2, and gets worse from there.

## Other settings that were tried

Longer training makes the same method more accurate. After 300 rounds with 10 local epochs and a learning rate of 0.003, the defended system has an accuracy of 78.2% ± 0.7. It detects 90.7% ± 1.4 of the attacks and rejects 0.7% ± 0.4 of the honest clients. The undefended system then has an accuracy of 78.9% ± 0.5 without attacks and 33.2% ± 2.7 under attack.

These settings differ from the paper's, so they are not part of the corrected results. They were compared on the validation set and by cross-validation, but the test set was not used just once: seven versions of this method were run on it. `results/corrected/runs.csv` has one row for every run. Its `version` column says which code and settings were used:

| `version` | Code and settings | `FL_CONFIG` to repeat it |
|---|---|---|
| `original_training_settings` | All corrections, same training settings as before (the corrected results above) | none |
| `without_repeated_rows` | All corrections, same training settings as before, no repeated rows in the training set | none, but with the option `dedup_train` |
| `10_epochs_300_rounds` | All corrections, 300 rounds, 10 local epochs, learning rate 0.003 | `{"local_epochs": 10, "local_lr": 0.003, "patience": null, "max_rounds": 300}` |
| `30_epochs_200_rounds` | All corrections, 200 rounds, 30 local epochs (defended system only) | `{"patience": null, "max_rounds": 200}` |
| `10_epochs_100_rounds` | All corrections, 100 rounds, 10 local epochs, learning rate 0.003 (defended system only) | `{"local_epochs": 10, "local_lr": 0.003, "patience": null, "max_rounds": 100}` |
| `corrections_1_to_8` | Without corrections 9 to 11, 10 local epochs, learning rate 0.003, stops after 15 rounds without improvement | `{"dropout": 0.3, "exact_decryption": false, "paper_adv_loss": false, "local_epochs": 10, "local_lr": 0.003, "patience": 15}` |
| `corrections_1_to_6` | Without corrections 7 to 11, same training settings as before | `{"softmax_output": true, "clamp_adv": true, "dropout": 0.3, "exact_decryption": false, "paper_adv_loss": false}` |

For example:

```bash
FL_CONFIG='{"patience": null, "max_rounds": 200}' python src/run_corrected.py defended 1 defended_1.json
python src/run_corrected.py defended 1 defended_1.json dedup_train
```

The defended runs of the last two versions do not repeat exactly (checked with seed 3), probably because they were made with other software versions or on a different processor. The settings in the table are not the reason: on the same computer, the code that made these runs and this code give the same results. For `corrections_1_to_8`, the repeat gave an accuracy of 74.5% instead of 73.2%, which is within the spread between seeds. All other runs that were repeated with this code and the software versions named in the README gave the same results to the last digit.

## Limitations that remain

- **The test patients are not new.** The 25,000 rows of the Kaggle dataset were generated from the records of 418 patients, and all patients in the test set also have rows in the training set. `python src/check_patient_overlap.py` shows this. The accuracy is therefore no estimate of performance on new patients.
- **The training set still has repeated rows.** Only 7,706 of its 19,956 rows are distinct. The repeats stay in because the thresholds of the clients' own checks were set on data that has them. If the repeats are removed too (option `dedup_train`), 64.7% ± 6.5 of the honest clients are rejected, and the accuracy of the defended system is 66.2% ± 1.7 instead of 74.8% ± 0.2. The undefended system then has an accuracy of 74.8% ± 0.7 without attacks and 43.2% ± 5.7 under attack.
- **Detection is specific to the simulated attacks.** Every backdoor attack is caught by the client's data check, because the trigger shifts yes/no columns in which that check allows no change. Data poisoning is caught by the client's model check. Both checks run on the client, so a real attacker could skip them.
- **The server detects only added noise.** Its anomaly score has a robust z-score term, but the median z-score of an update is always 1. What separates updates is the variance of their values. With five clients or fewer, the server never rejects any.
- **There is no formal privacy guarantee.** The encryption is a simulation that adds a little noise, and no privacy budget (ε) has been calculated for the noise added to the gradients.
