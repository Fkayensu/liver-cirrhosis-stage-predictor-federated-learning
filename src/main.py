import os
from data_preprocessing import load_and_preprocess_data
from experiments import run_federated_experiments, run_scalability_experiment, run_accuracy_experiments

FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'liver_cirrhosis.csv')

def main():
    splits = load_and_preprocess_data(FILE_PATH)
    run_federated_experiments(*splits, num_runs=3, num_clients=20)
    run_scalability_experiment(*splits, client_counts=range(2, 21, 2))
    run_accuracy_experiments(*splits, FILE_PATH)

if __name__ == "__main__":
    main()
