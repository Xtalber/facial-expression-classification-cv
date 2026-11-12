"""Data loader for Facial Expression / Face Classification (Olivetti Faces)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_olivetti_faces


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_olivetti_faces(shuffle=True, random_state=42)
    df = pd.DataFrame(ds.data, columns=[f"px_{i}" for i in range(ds.data.shape[1])])
    df["target"] = ds.target
    return df, "target"
