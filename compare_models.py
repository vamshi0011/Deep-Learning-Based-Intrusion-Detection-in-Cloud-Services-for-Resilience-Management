"""Save a comparison plot without requiring a desktop display."""

import pandas as pd
from matplotlib.figure import Figure

from generate_datasets import DATA, SPLITS


def compare(directory=DATA):
    order = [f"{n}/{100 - n}" for n in SPLITS]
    fig = Figure(figsize=(9, 4), layout="constrained")
    accuracy, f1 = fig.subplots(1, 2)
    for key, label in (("dbn", "RBM + logistic"), ("gan", "GAN + logistic")):
        results = pd.read_csv(directory / f"{key}_results_comparison.csv")
        results = results.set_index("split", verify_integrity=True).loc[order]
        accuracy.plot(order, results.accuracy, marker="o", label=label)
        f1.plot(order, results.f1, marker="o", label=label)
        if key == "dbn":
            accuracy.plot(order, results.baseline_accuracy, "--", label="Majority")
    for axis, title in ((accuracy, "Accuracy"), (f1, "Attack F1")):
        axis.set(title=title, xlabel="Train / test (%)", ylim=(-0.03, 1.03))
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Synthetic traffic • random labels")
    path = directory / "comparison.png"
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    compare()
