"""Prepare the existing historical electricity demo and smaller local sample."""
from pathlib import Path

import pandas as pd

from ml.model_pipeline import DATA_PATH

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def prepare_samples(df, building_id=32):
    sample = df[(df["building_id"] == building_id) & (df["meter"] == 0)].copy()
    sample = sample.sort_values("timestamp")
    if sample.empty:
        raise ValueError(f"No electricity readings for building {building_id}")
    return sample.iloc[:250], sample


def main(path=DATA_PATH, directory=SAMPLE_DIR):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    small, demo = prepare_samples(pd.read_csv(path))
    small.to_csv(directory / "sample_input.csv", index=False)
    demo.to_json(directory / "sample_real.json", orient="records")
    print(f"Prepared {len(small)} local and {len(demo)} historical demo readings")


if __name__ == "__main__":
    main()
