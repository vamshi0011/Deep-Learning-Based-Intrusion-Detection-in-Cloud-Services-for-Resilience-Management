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
