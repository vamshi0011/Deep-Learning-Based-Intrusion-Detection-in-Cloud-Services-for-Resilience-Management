# Threshold Lab · Intrusion detection experiments

**[Open the live dashboard](https://vamshi0011.github.io/Deep-Learning-Based-Intrusion-Detection-in-Cloud-Services-for-Resilience-Management/)** · [Release notes](CHANGELOG.md) · [MIT licence](LICENSE)

How can a model get 70.5% accuracy and miss every attack? Explore a synthetic example, then compare two alert thresholds on your own scores.

[Download the HTML file](https://github.com/vamshi0011/Deep-Learning-Based-Intrusion-Detection-in-Cloud-Services-for-Resilience-Management/raw/refs/heads/main/docs/index.html)

Open the downloaded file in a browser. It runs locally without Python, a server or any external libraries.

1. Start with the GAN example at 0.500. All 141 normal rows are cleared, but all 59 attacks are missed. That still gives 70.5% accuracy.
2. Select **Try a threshold of 0.300**. How many attacks do you catch now? How many normal rows trigger alerts?
3. Switch to the RBM example at the same threshold. Compare recall and precision before moving the slider again.
4. In **Compare two thresholds**, compare the counts with the fixed 0.500 reference. Select **Download results (CSV)** to save both rows. Metrics use fractions from 0 to 1 in the CSV. Only the dataset identifier, thresholds, counts and metrics are exported.

## What the experiment compares

Compare two ways to prepare tabular traffic features for logistic regression.
One path uses a single restricted Boltzmann machine (RBM). The other trains
a generative adversarial network (GAN) on the minority class and adds
synthetic feature vectors to balance the training labels.

**Scope** — This is a pipeline demonstration. The generator assigns random
labels independently of traffic features. A model can reach about 70% accuracy
by predicting Normal every time while missing every Attack. Use the majority
baseline, recall and F1 to spot this failure.

![Example run showing accuracy close to the majority baseline and low Attack F1](docs/example.png)

## Run locally

Use Python 3.12 from the repository root. Create an isolated environment with
`python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in
Windows PowerShell or `source .venv/bin/activate` on Linux or macOS.

```sh
python -m pip install -r requirements.txt
python generate_datasets.py
python intrusion_dbn.py
python intrusion_gan.py
python compare_models.py
```

The first script replaces eight generated CSVs under `data/`. Keep original
datasets elsewhere. Each subsequent command writes into that same directory.
To try just the RBM path, run the first three commands.

| Output in data/ | Contents |
| --- | --- |
| train_80.csv and test_20.csv | 800 training and 200 test rows, with three more pairs at 70/30, 60/40 and 50/50 |
| dbn_results_comparison.csv | RBM features and logistic regression. The filename retains the original DBN abbreviation |
| gan_results_comparison.csv | Logistic regression trained after GAN augmentation |
| comparison.png | Accuracy and Attack F1 by split |

## Explore your own results

Each model exports one score file per split, such as `data/gan_scores_70.csv` for the 70/30 run. In the lab, expand **Use your own scores** and choose a file. Only the label and Attack score are needed. Here is a complete example you can save as a CSV.

```csv
label,score
Attack,0.50
Attack,0.49
Normal,0.83
Normal,0.02
```

At 0.500 this gives one true positive, one false negative, one false positive and one true negative. Each metric is 50%. Scores exactly at the threshold count as alerts. Files stay on your device.

The two built-in examples are snapshots of the 80/20 run. Load a fresh export to inspect a different run. A score is a model output, not a calibrated estimate of real-world risk. For a new study, tune on validation data and evaluate only once on an untouched test set.

## How it works

```mermaid
flowchart TD
    A[1,000 simulated records] --> B[Shuffle once and partition]
    B --> C[Fit encoder and scaler on training rows]
    B --> D[Reserve test rows]
    C --> E[RBM features]
    C --> F[Train minority GAN and balance classes]
    E --> G[Logistic regression on RBM features]
    F --> H[Logistic regression on balanced data]
    D --> I[Evaluate on held-out rows]
    G --> I
    H --> I
    I --> J[Metric tables and chart]
```

Each split uses all 1,000 records. Rows are disjoint inside a pair and reused
across pairs. The four scores are correlated. The shared preprocessing in
`experiment.py` one-hot encodes protocol, service and flag, ignores unseen
categories, and scales numeric features to the unit interval. The target
column is `attack_type` with values `Normal` and `Attack`.

Each model reports accuracy, precision, recall and F1 with Attack as the
positive class. Undefined precision or recall is recorded as zero. Baseline
accuracy uses the most frequent training label. For example, on the bundled
80/20 example both models scored 70.5% accuracy and zero Attack recall.

The GAN runs ten alternating updates per split. Its continuous outputs can
include fractional one-hot values. They are experimental feature vectors.
No real traffic is captured or evaluated. Before drawing conclusions about
detection quality, evaluate on independently labeled traffic with a separate
holdout and compare against simpler classifiers. Results can vary across
TensorFlow versions and hardware.

## Development

Run `python -m unittest discover -s tests -v`. The GitHub Actions workflow
also runs the complete example on Linux. See [Contributing](CONTRIBUTING.md).
