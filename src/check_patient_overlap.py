"""
How many patients are behind the 25,000 rows, and do the test patients also appear in training?

The dataset is an expanded version of the Mayo Clinic primary biliary cirrhosis (PBC) study of 418 patients.
Each row is matched to the patient it was made from: by follow-up days, bilirubin and albumin if these equal
one patient's values (together they identify each of the 418), otherwise to the patient with the most values
in common.

usage: python src/check_patient_overlap.py [PBC_CSV]

PBC_CSV is the original study, survival::pbc in R. By default it is read from the Rdatasets copy on GitHub.
"""
import os
import sys
import numpy as np
import pandas as pd
from data_preprocessing import preprocess_data, split_rows

FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'liver_cirrhosis.csv')
PBC_URL = 'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/pbc.csv'

def load_original_study(path):
    """The 418 patients, with the column names and codes of the expanded dataset."""
    pbc = pd.read_csv(path)
    no_yes = {0: 'N', 1: 'Y'}
    return pd.DataFrame({
        'N_Days': pbc['time'],
        'Status': pbc['status'].map({0: 'C', 1: 'CL', 2: 'D'}),
        'Drug': pbc['trt'].map({1: 'D-penicillamine', 2: 'Placebo'}),
        'Age': (pbc['age'] * 365.25).round(),  # in days
        'Sex': pbc['sex'].str.upper(),
        'Ascites': pbc['ascites'].map(no_yes),
        'Hepatomegaly': pbc['hepato'].map(no_yes),
        'Spiders': pbc['spiders'].map(no_yes),
        'Edema': pbc['edema'].map({0: 'N', 0.5: 'S', 1: 'Y'}),
        'Bilirubin': pbc['bili'],
        'Cholesterol': pbc['chol'],
        'Albumin': pbc['albumin'],
        'Copper': pbc['copper'],
        'Alk_Phos': pbc['alk.phos'],
        'SGOT': pbc['ast'],
        'Tryglicerides': pbc['trig'],
        'Platelets': pbc['platelet'],
        'Prothrombin': pbc['protime'],
    })

def match_patients(rows, patients):
    """Index of the source patient of every row, and whether the three identifying values matched exactly."""
    key = ['N_Days', 'Bilirubin', 'Albumin']
    lookup = {values: i for i, values in enumerate(patients[key].itertuples(index=False, name=None))}
    assert len(lookup) == len(patients), 'the key does not identify the patients'
    by_key = np.array([lookup.get(values, -1) for values in rows[key].itertuples(index=False, name=None)])

    # Values that each row has in common with each patient. Values missing from the study never match.
    in_common = np.zeros((len(rows), len(patients)), dtype=np.int8)
    for column in patients:
        in_common += rows[column].to_numpy()[:, None] == patients[column].to_numpy()[None, :]
    return np.where(by_key >= 0, by_key, in_common.argmax(axis=1)), by_key >= 0

def main():
    patients = load_original_study(sys.argv[1] if len(sys.argv) > 1 else PBC_URL)
    data = pd.read_csv(FILE_PATH)
    patient, exact = match_patients(data, patients)
    print(f'{len(data)} rows come from {len(np.unique(patient))} of the {len(patients)} patients, '
          f'with a median of {np.median(np.bincount(patient)):.0f} rows per patient.')
    print(f'{exact.mean():.1%} of the rows match a patient on follow-up days, bilirubin and albumin.')

    train_idx, val_idx, test_idx = split_rows(*preprocess_data(data))
    rows_in_training = np.bincount(patient[train_idx], minlength=len(patients))
    for name, idx in (('Validation', val_idx), ('Test', test_idx)):
        same_patient = rows_in_training[patient[idx]]
        print(f'{name}: {len(idx)} rows from {len(np.unique(patient[idx]))} patients. '
              f'{(same_patient > 0).mean():.1%} have rows of the same patient in training '
              f'(median {np.median(same_patient):.0f}).')

if __name__ == "__main__":
    main()
