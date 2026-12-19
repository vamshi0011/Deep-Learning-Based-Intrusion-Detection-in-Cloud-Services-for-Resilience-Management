"""Shared, train-only feature processing and evaluation."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from generate_datasets import DATA, SPLITS

CATEGORIES = ["protocol_type", "service", "flag"]


def preprocess_data(train_path, test_path):
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    for frame in (train, test):
        frame.columns = frame.columns.str.strip("'")
        if frame.empty or frame.isna().any().any():
            raise ValueError("Input must contain complete rows")
    y_train, y_test = train.pop("attack_type"), test.pop("attack_type")
    if set(y_train) != {"Normal", "Attack"} or not set(y_test) <= set(y_train):
        raise ValueError("Expected Normal and Attack labels in training and known test labels")
    transformer = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES)],
        remainder=MinMaxScaler(clip=True),
    )
    return transformer.fit_transform(train), transformer.transform(test), y_train, y_test


def attack_scores(model, holdout):
    """Select the Attack column by name, regardless of class order."""
    index = list(model.classes_).index("Attack")
    return model.predict_proba(holdout)[:, index]


def evaluate(name, predict, directory=DATA, *, scores=False):
    rows = []
    for percent in SPLITS:
        train = directory / f"train_{percent}.csv"
        test = directory / f"test_{100 - percent}.csv"
        if not train.exists() or not test.exists():
            raise FileNotFoundError("Run python generate_datasets.py first")
        x, holdout, labels, truth = preprocess_data(train, test)
        predictions = predict(x, labels, holdout)
        if scores:
            values = np.asarray(predictions, dtype=float)
            if (values.shape != (len(truth),) or not np.isfinite(values).all()
                    or (values < 0).any() or (values > 1).any()):
                raise ValueError("Expected one finite score from 0 to 1 per test row")
            pd.DataFrame({"label": truth, "score": values}).to_csv(
                directory / f"{name}_scores_{percent}.csv", index=False
            )
            predictions = np.where(values >= 0.5, "Attack", "Normal")
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predictions, average="binary", pos_label="Attack", zero_division=0
        )
        rows.append(dict(
            split=f"{percent}/{100 - percent}",
            accuracy=accuracy_score(truth, predictions),
            precision=precision, recall=recall, f1=f1,
            baseline_accuracy=(truth == labels.mode().iloc[0]).mean(),
        ))
    results = pd.DataFrame(rows)
    results.to_csv(directory / f"{name}_results_comparison.csv", index=False)
    print(results.to_string(index=False))
    return results
