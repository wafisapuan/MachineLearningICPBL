"""Fixed-length sequences for the (optional) LSTM. Owner: Akif"""
import numpy as np
import pandas as pd

from src.config import LEFT_JOINTS, SEQ_LEN, state


def _validate_length(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")


def to_fixed_length(df: pd.DataFrame, n: int = SEQ_LEN) -> np.ndarray:
    """Resample the 13 left-side state channels to n steps -> array (n, 13)."""
    _validate_length(n)
    if df.empty:
        raise ValueError("episode must contain at least one row")

    columns = state(LEFT_JOINTS)
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing state columns: {missing}")

    values = df[columns].apply(pd.to_numeric, errors="coerce")
    x = values.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("State columns must contain only finite numeric values")

    old = np.linspace(0, 1, len(x))
    new = np.linspace(0, 1, n)
    return np.stack([np.interp(new, old, x[:, j]) for j in range(x.shape[1])], axis=1)


def build_sequences(episodes: dict, n: int = SEQ_LEN) -> tuple[np.ndarray, list[str]]:
    """{id: DataFrame} -> (array (N, n, 13), list of ids)."""
    _validate_length(n)
    ids = list(episodes)
    if not ids:
        return np.empty((0, n, len(LEFT_JOINTS)), dtype=float), ids
    return np.stack([to_fixed_length(episodes[i], n) for i in ids]), ids
