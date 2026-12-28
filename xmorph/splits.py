"""Global patient groups; sample identifiers are local to their class."""

import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ("glioma", "meningioma", "pituitary", "non_tumor")
KEY = ["class_name", "sample_id"]


def manifest(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d = d[KEY + ["patient_id"]].apply(lambda s: s.str.strip())
    if (
        d.isin(["", "nan", "None", "unknown", "NA"]).any().any()
        or d.duplicated(KEY).any()
    ):
        raise ValueError("Missing identifiers or duplicate class/sample pairs")
    if not set(d.class_name) <= set(CLASSES):
        raise ValueError("Unknown class")
    return d.sort_values(KEY).reset_index(drop=True)


def folds(d, n=5):
    y = d.class_name.to_numpy()
    g = d.patient_id.to_numpy()
    if n < 2 or d.groupby("class_name").patient_id.nunique().min() < n:
        raise ValueError("Need at least one distinct patient per fold in each class")
    out = np.full(len(y), -1)
    for i, (tr, te) in enumerate(
        StratifiedGroupKFold(n, shuffle=True, random_state=42).split(y, y, g)
    ):
        if set(g[tr]) & set(g[te]) or set(y[te]) != set(y) or set(y[tr]) != set(y):
            raise ValueError("Invalid patient or class coverage; review fold count")
        out[te] = i
    if (out < 0).any():
        raise ValueError("Incomplete split")
    return out


def create_split(dataset_folder):
    d = manifest(Path(dataset_folder) / "patients.csv")
    f = folds(d)
    return {
        k: {c: d.loc[(d.class_name == c) & m, "sample_id"].tolist() for c in CLASSES}
        for k, m in [("train", f >= 2), ("val", f == 1), ("test", f == 0)]
    }


def flatten_ids(splits_dict, partition):
    return {(c, i) for c, ids in splits_dict[partition].items() for i in ids}
