# Liver Cirrhosis Stage Predictor using Secure Federated Learning

This repository contains a federated learning (FL) system that predicts liver cirrhosis stages (1, 2 or 3) from patient data distributed across multiple clients. It defends the training against adversarial attacks, simulates those attacks, and measures how well the defenses work. It is the code for this paper:

> Frederick Ayensu, Claude Turner and Isaac Osunmakinde, "Enhancing Federated Learning Security with a Defense Framework Against Adversarial Attacks in Privacy-Sensitive Healthcare Applications", IJACSA 16(5), 2025, [doi:10.14569/IJACSA.2025.0160501](https://doi.org/10.14569/IJACSA.2025.0160501)

> [!WARNING]
> **The accuracy figures do not apply to new patients.** The 25,000 rows of the public Kaggle dataset were generated from the records of 418 patients, and all patients in the test set also have rows in the training set. The figures show how well the model recognizes patients it has already seen, not how it would perform in a clinic.

## Corrected results

This version corrects errors in the attack simulation, the defense and the evaluation. Its results replace those in the paper. [CORRECTIONS.md](CORRECTIONS.md) lists every correction.

| | Paper | Corrected |
|---|---|---|
| Accuracy of the defended system, under attack | 86.0% | 71.5% ± 0.8 |
| Accuracy of an undefended system, without attacks | 90.1% | 74.8% ± 0.7 |
| Accuracy of an undefended system, under attack | not tested | 43.2% ± 5.7 |
| Attacks detected | 84.3% | 83.7% ± 4.7 |
| Honest clients rejected by mistake | 0.15% | 1.3% ± 0.3 |

These are means ± standard deviations over five random seeds, on test rows without an exact copy in the training set. The repeated rows of the dataset are removed. The training settings are unchanged, but three thresholds of the clients' own checks are new: without the repeated rows, the old ones rejected 64.7% of the honest clients ([details](CORRECTIONS.md#thresholds-of-the-model-check)).

![Initial Federated Learning Setup](fl_architecture.png)
![Defense-Enhanced Federated Learning Setup](FL-enhanced.png)

## Overview

Federated Learning enables collaborative model training across decentralized clients without sharing raw data. This project extends traditional FL by integrating:
- **Differential Privacy Techniques**: Clips gradients and adds noise to them. No formal privacy guarantee has been calculated.
- **Adversarial Training**: Trains on slightly perturbed inputs as well as on the original ones.
- **Defense Mechanisms**: Detects and mitigates data poisoning, model poisoning, backdoor, and man-in-the-middle (MITM) attacks.
- **Performance Monitoring**: Tracks latency, scalability, and security metrics across training rounds.

The system trains a neural network (`CirrhosisPredictor`) to classify cirrhosis stages using simulated client datasets, with a focus on security, scalability, and accuracy.

## Project Structure

```
liver-cirrhosis-stage-predictor-federated-learning/
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── federated_learning.py
│   ├── baseline_fl.py
│   ├── evaluation.py
│   ├── clients_defense.py
│   ├── server_defense.py
│   ├── attack_simulation.py
│   ├── encryption.py
│   ├── performance.py
│   ├── experiments.py
│   ├── main.py
│   ├── run_corrected.py
│   └── check_patient_overlap.py
├── tests/
├── data/
├── results/
│   ├── corrected/
│   └── published/
├── CORRECTIONS.md
└── README.md
```

## Components

### 1. Data Preprocessing (`data_preprocessing.py`)
- Loads CSV data, removes rows with missing values, and encodes the target (`Stage`) as 0, 1, 2.
- Applies one-hot encoding to categorical features and standardizes all features.
- Splits data into training (7,706 rows), validation (969) and test (964) sets, and distributes the training set among clients. Repeated rows are removed, and the sets share no identical rows.

### 2. Model Architecture (`model.py`)
- `CirrhosisPredictor`: A multi-layer perceptron with:
  - Layers: Input → 256 → 128 → 64 → 3 (output)
  - ReLU activations and 10% dropout for regularization. The output is logits.

### 3. Federated Learning (`federated_learning.py`)
- Trains with 30 local epochs per client in each round, until accuracy on the validation set has not improved for 5 rounds, or for 100 rounds.
- Integrates client-side training with gradient clipping, noise and adversarial training.
- Simulates attacks (data poisoning, model poisoning, backdoor, MITM) with a 20% probability per client in each round.
- Uses `FederatedDefender` for secure aggregation and attack detection.

### 4. Undefended Baseline (`baseline_fl.py`)
- Plain federated averaging, with or without the same attacks.

### 5. Client-Side Defenses (`clients_defense.py`)
- **Data Validation**: Checks for NaN values, outliers and label distribution anomalies.
- **Model Validation**: Ensures accuracy, loss, adversarial consistency and backdoor resistance.
- **Training**: Supports gradient clipping, noise and adversarial example generation (FGSM).

### 6. Server-Side Defenses (`server_defense.py`)
- `FederatedDefender`:
  - Rejects updates whose values vary much more than those of the other clients.
  - Applies trimmed mean aggregation to mitigate outliers.
  - Checks the global model on the validation set and rolls back to the best model if accuracy drops.

### 7. Attack Simulation (`attack_simulation.py`)
- Simulates:
  - **Data Poisoning**: Flips labels for 30% of a client's data.
  - **Model Poisoning**: Adds noise to model parameters.
  - **Backdoor**: Adds a trigger to 10% of a client's data and labels it as stage 3.
  - **MITM**: Adds noise to encrypted updates on their way to the server.

### 8. Encryption Simulation (`encryption.py`)
- Simulates encryption/decryption by adding/removing noise to model parameters. It is a stand-in and does not protect them.

### 9. Evaluation (`evaluation.py`)
- Computes accuracy, precision, recall and F1-score per class.
- Generates formatted performance reports.

### 10. Performance Monitoring (`performance.py`)
- Tracks aggregation/validation latency, round times and scalability metrics.
- Reports security metrics (e.g., detection rate, false positives) and attack counts.

### 11. Experiments (`experiments.py`)
- **Federated Experiments**: Runs FL for multiple rounds, generating ROC curves, confusion matrices and latency reports.
- **Scalability Experiments**: Tests performance with varying client counts.
- **Accuracy Experiments**: Evaluates accuracy vs. client count and sample size.

### 12. Main Execution (`main.py`)
- Orchestrates data loading, preprocessing and experiment execution.

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch 1.8+
- Dependencies: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

### Installation

1. Clone this repository:
```bash
git clone https://github.com/fkayensu/liver-cirrhosis-stage-predictor-federated-learning.git
cd liver-cirrhosis-stage-predictor-federated-learning
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Data

The dataset is in `data/liver_cirrhosis.csv` and comes from [Kaggle](https://www.kaggle.com/datasets/aadarshvelu/liver-cirrhosis-stage-classification/data). It contains patient features and a 'Stage' column with values 1, 2, 3. As published there, 15,361 of its 25,000 rows repeat an earlier row ([Arifin et al., 2025](https://jurnal.polibatam.ac.id/index.php/JAIC/article/download/11011/3051) report the same number). To see how the rows trace back to 418 patients:

```bash
python src/check_patient_overlap.py
```

### Running the Project

To repeat one run from the results table, choose a system (`defended`, `baseline` or `baseline_attacked`), a seed from 1 to 5 and an output file:

```bash
python src/run_corrected.py defended 1 defended_1.json
```

On one core of a server processor, a run takes between 1 and 9 minutes, depending on when training stops. With Python 3.13, PyTorch 2.16 and NumPy 2.5, the results repeat to the last digit (checked for all 15 runs behind the corrected results). With other versions or on another type of processor, rounding differences can change when training stops, and with it the result.

To run all experiments and save the figures in `results/`:

```bash
python src/main.py
```

This trains the defended system 33 times, which takes a few hours.

To test the corrections, which takes a few seconds:

```bash
python -m unittest discover tests
```

## Federated Learning Process

1. Initialization: The server initializes a global CirrhosisPredictor model.
2. Rounds:
   - Random attacks are simulated on 20% of clients.
   - Clients check their data, train local models with gradient clipping, noise and adversarial training, and check the result.
   - Updates are encrypted (simulated), checked by the server, and aggregated.
   - The global model is checked on the validation set and rolled back if its accuracy has dropped.
3. Output: The model of the last round is evaluated on the test set. Metrics, plots, and reports are saved in results/.

## Results

- `results/corrected/runs.csv`: The results of every run on the test set, one row per run.
- `results/corrected/threshold_tuning.csv`: The validation runs behind the new thresholds, one row per run.
- `results/published/`: The figures and log from before the corrections. The results above replace them.

## Privacy and Security

- Privacy: Data stays local and noise is added to the gradients, but there is no formal privacy guarantee.
- Security: The defenses are designed for the simulated attacks. Backdoor attacks and most data poisoning attacks are caught by checks that run on the client, which a real attacker could skip.
- Encryption: Simulated only. It does not protect model updates.

[CORRECTIONS.md](CORRECTIONS.md#limitations-that-remain) has more on these limitations.

## Acknowledgments

- The dataset used in this project is sourced from [kaggle](https://www.kaggle.com/datasets/aadarshvelu/liver-cirrhosis-stage-classification/data). It is an expanded version of the Mayo Clinic study of 418 patients with primary biliary cirrhosis.
