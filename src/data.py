"""Chargement et préparation des données PTB-XL."""
from pathlib import Path
import ast

import numpy as np
import pandas as pd

import wfdb
from src.preprocessing import bandpass_filter

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def load_metadata(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge les métadonnées des ECG et la table des codes diagnostiques."""
    df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    scp_diag = scp[scp["diagnostic"] == 1]
    return df, scp_diag


def to_superclasses(codes: dict, scp_diag: pd.DataFrame) -> list:
    """Traduit les codes SCP d'un ECG en liste triée de super-classes."""
    classes = {scp_diag.loc[c, "diagnostic_class"] for c in codes if c in scp_diag.index}
    return sorted(classes)


def encode_labels(superclasses: list) -> np.ndarray:
    """Encodage multi-hot : ["MI", "STTC"] -> [0, 1, 1, 0, 0]."""
    encodage = np.zeros(5,dtype=int)
    for x in superclasses:
        ind = CLASSES.index(x)
        encodage[ind] = 1
    return encodage

def load_signals(df: pd.DataFrame, data_dir: Path) -> np.ndarray:
    """Charge et filtre tous les ECG de df -> tableau (nb_ECG, 1000, 12) en float32."""
    X = np.empty((len(df), 1000, 12), dtype=np.float32)   # table finale réservée d'avance
    for i, ecg_id in enumerate(df.index):
        if i % 1000 == 0:
            print(f"{i} / {len(df)} ECG chargés")
        path = str(data_dir / df.loc[ecg_id, "filename_lr"])
        signal, _ = wfdb.rdsamp(path)
        X[i] = bandpass_filter(signal)                     
    return X


def load_splits(data_dir:Path) -> tuple[np.ndarray,...]:
    X = np.load(data_dir / "X.npy")
    y = np.load(data_dir / "y.npy")
    folds = np.load(data_dir / "folds.npy")

    train = folds <= 8 #applique la comparaison à chaque élément séparément, et renvoie un tableau de booléens de même taille
    validation = (folds == 9)
    test = (folds == 10)

    X_train = X[train]
    y_train = y[train]

    X_test = X[test]
    y_test = y[test]

    X_validation = X[validation]
    y_validation = y[validation]

    del X,y

    return X_train, y_train, X_validation, y_validation, X_test, y_test


