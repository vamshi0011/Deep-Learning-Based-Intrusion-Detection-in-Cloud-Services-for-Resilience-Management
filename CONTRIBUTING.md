# Contributing

Follow the setup in [README.md](README.md) and create a branch for one change.
Run the following from the repository root.

```sh
python -m unittest discover -s tests -v
python generate_datasets.py
python intrusion_dbn.py
python intrusion_gan.py
python compare_models.py
```

Keep generated CSVs, credentials and network logs out of commits. Use small
synthetic fixtures for regression tests. Fit transformations on training rows
only and use the same test rows for both models.

In a pull request, describe the problem, the change and how to reproduce it.
For evaluation changes, include the split, seed, baseline and Attack recall
alongside accuracy. For bugs, include the Python version, operating system,
command and a minimal example without private data.

## Check the offline dashboard

Run the experiment first. Install the optional browser test dependency with
`python -m pip install "playwright>=1.50,<2"`, then run
`python -m playwright install chromium` and `python checks/dashboard.py`.
The check opens the local HTML at phone and desktop widths and exercises
model selection, the threshold, CSV upload and invalid input handling.
