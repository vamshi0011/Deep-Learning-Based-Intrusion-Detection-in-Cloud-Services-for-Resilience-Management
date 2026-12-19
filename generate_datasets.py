"""Create four paired partitions of the same synthetic sample."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SPLITS = (80, 70, 60, 50)


def generate_data(size=1000, seed=42):
    """Labels are independent of features. Use for smoke tests only."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "duration": rng.integers(0, 5000, size),
        "protocol_type": rng.choice(["TCP", "UDP", "ICMP"], size),
        "service": rng.choice(["HTTP", "FTP", "SSH", "DNS", "SMTP"], size),
        "flag": rng.choice(["SF", "S0", "REJ", "RSTO", "SH"], size),
        "src_bytes": rng.integers(0, 10000, size),
        "dst_bytes": rng.integers(0, 10000, size),
        "count": rng.integers(0, 100, size),
        "same_srv_rate": rng.random(size),
        "diff_srv_rate": rng.random(size),
        "dst_host_count": rng.integers(1, 255, size),
        "attack_type": rng.choice(["Normal", "Attack"], size, p=[0.7, 0.3]),
    })


def write_splits(frame, directory=DATA):
    if len(frame) < 2:
        raise ValueError("At least two rows are required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shuffled = frame.sample(frac=1, random_state=42)
    for percent in SPLITS:
        cut = len(frame) * percent // 100
        for name, rows in (
            (f"train_{percent}", shuffled.iloc[:cut]),
            (f"test_{100 - percent}", shuffled.iloc[cut:]),
        ):
            path = directory / f"{name}.csv"
            rows.to_csv(path, index=False)
            print(f"{path.name}: {len(rows)} rows")


if __name__ == "__main__":
    write_splits(generate_data())
