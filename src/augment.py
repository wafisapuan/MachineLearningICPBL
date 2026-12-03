"""Data augmentation for raw episodes. Owner: Imran

Rules:
  - Augment ONLY the training part of each CV fold.
  - Never augment validation, hold-out, or demo data.
  - Keep the original episode id with every copy (for GroupKFold).
  - Keep changes small: a fail must not start to look like a success.

Works on both CSV formats (real: ``state.*``; sim/test-day: ``observation.state.*``),
because columns are found by prefix, never by joint name.

Every augmented copy is checked before it is returned:
  - same columns in the same order as the original
  - every joint column numeric and finite
  - timestamps strictly increasing, sampled at the original rate (seconds, not frames)

What each method changes, and why it is safe:
  jitter           small sensor noise on the *measured* (state) channels only;
                   commanded (action) values stay clean.
  speed_change     the whole motion 10% faster or slower; the sampling rate stays the same.
  time_shift       a little idle time trimmed at the start/end; never cuts into the
                   part where the hand is closed (grasp -> release).
  magnitude_scale  arm motion slightly bigger/smaller around its mean, state and action
                   together; hand channels untouched (how far the fingers close is a clue).
"""
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE

rng = np.random.default_rng(RANDOM_STATE)

TIME_COL = "timestamp"
META_COLS = ("frame_index", "episode_index", "index", "task_index")
STATE_PREFIXES = ("observation.state.", "state.")
ACTION_PREFIX = "action."
HAND_WORDS = ("hand", "thumb", "index", "middle", "ring", "pinky")
MIN_HAND_SPAN = 0.1        # rad; a hand channel must move at least this much to count as gripping
JITTER_SMOOTH_S = 0.25     # seconds; jitter is smooth wobble, not frame-to-frame static


# ---------------------------------------------------------------- helpers
def _rng(r):
    return rng if r is None else r


def _strip(col: str) -> str:
    """'observation.state.left_index' / 'state.l_hand_index' / 'action.l_sh_p' -> joint name"""
    for p in STATE_PREFIXES + (ACTION_PREFIX,):
        if col.startswith(p):
            return col[len(p):]
    return col


def columns(df: pd.DataFrame) -> dict:
    """Group the columns of one episode by role (works for real and sim formats)."""
    joint = [c for c in df.columns if c.startswith(STATE_PREFIXES + (ACTION_PREFIX,))]
    state = [c for c in joint if c.startswith(STATE_PREFIXES)]
    action = [c for c in joint if c.startswith(ACTION_PREFIX)]
    hand = [c for c in joint if any(w in _strip(c) for w in HAND_WORDS)]
    return {"joint": joint, "state": state, "action": action, "hand": hand,
            "arm": [c for c in joint if c not in hand],
            "meta": [c for c in META_COLS if c in df.columns]}


def _dt(df: pd.DataFrame) -> float:
    """Sampling interval in seconds (median, so one odd step can't distort it)."""
    return float(np.median(np.diff(df[TIME_COL].to_numpy(dtype=float))))


def _renumber(out: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """Fresh 0..n-1 row index; frame_index / index counted up again; ids copied."""
    out = out.reset_index(drop=True)
    n = len(out)
    if "frame_index" in out:
        out["frame_index"] = np.arange(n, dtype=original["frame_index"].dtype)
    if "index" in out:
        out["index"] = (int(original["index"].iloc[0]) + np.arange(n)).astype(original["index"].dtype)
    for c in ("episode_index", "task_index"):
        if c in out:
            out[c] = original[c].iloc[0]
    return out[original.columns]


def _hand_closed_mask(df: pd.DataFrame) -> np.ndarray:
    """True for frames where any hand channel has moved more than half its range
    away from its starting value (= the hand is gripping). Works for either hand."""
    hand_state = [c for c in columns(df)["hand"] if c.startswith(STATE_PREFIXES)]
    if not hand_state:
        return np.zeros(len(df), dtype=bool)
    x = df[hand_state].to_numpy(dtype=float)
    span = np.ptp(x, axis=0)
    moving = span > MIN_HAND_SPAN          # ignore the idle hand: tiny noise is not a grip
    if not moving.any():
        return np.zeros(len(df), dtype=bool)
    rel = np.abs(x[:, moving] - x[0, moving]) / span[moving]
    return (rel > 0.5).any(axis=1)


def validate_episode(aug: pd.DataFrame, original: pd.DataFrame) -> None:
    """Raise ValueError if an augmented copy breaks the pipeline's input contract."""
    if list(aug.columns) != list(original.columns):
        raise ValueError("augmented episode must keep the original columns in order")
    if len(aug) < 2:
        raise ValueError("augmented episode must have at least 2 rows")
    vals = aug[columns(aug)["joint"]].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("augmented joint channels must be finite")
    t = aug[TIME_COL].to_numpy(dtype=float)
    if not (np.diff(t) > 0).all():
        raise ValueError("augmented timestamps must be strictly increasing")


# ---------------------------------------------------------------- methods
def _smooth_noise(n: int, n_channels: int, window: int, r) -> np.ndarray:
    """Gaussian noise smoothed with a moving average, rescaled to std 1 per channel."""
    z = r.normal(0.0, 1.0, (n + window - 1, n_channels))
    kernel = np.ones(window) / window
    sm = np.stack([np.convolve(z[:, j], kernel, mode="valid") for j in range(n_channels)], axis=1)
    return sm / (sm.std(axis=0, keepdims=True) + 1e-12)


def jitter(df: pd.DataFrame, sigma_frac: float = 0.003, rng=None) -> pd.DataFrame:
    """Add smooth Gaussian noise (sigma = sigma_frac × each joint's range) to measured
    (state) channels only. Commanded (action) channels are what the robot was told to
    do, so they carry no sensor noise.

    Default 0.003: the sensors' own noise, estimated from the 2nd differences of the
    real and sim data, is about 0.3% of each joint's range (median; real 0.0035, sim 0.0031).

    The noise is smoothed over JITTER_SMOOTH_S seconds: independent noise on every
    frame makes the arm look like it is shaking and inflates path-length / speed
    features by several standard deviations, which would change what a fail looks like."""
    r = _rng(rng)
    out = df.copy()
    cols = columns(df)["state"]
    x = out[cols].to_numpy(dtype=float)
    sigma = sigma_frac * np.ptp(x, axis=0)            # 0 for channels that never move
    window = max(1, int(round(JITTER_SMOOTH_S / _dt(df))))
    out[cols] = x + _smooth_noise(len(x), x.shape[1], window, r) * sigma
    return _renumber(out, df)


def speed_change(df: pd.DataFrame, low: float = 0.9, high: float = 1.1, rng=None) -> pd.DataFrame:
    """Resample the episode to 90–110% of its duration. The sampling rate (seconds
    per row) stays the same, so the copy simply has more or fewer rows."""
    r = _rng(rng)
    factor = float(r.uniform(low, high))
    t = df[TIME_COL].to_numpy(dtype=float)
    dt = _dt(df)
    n_new = max(2, int(round(len(df) * factor)))
    t_new = t[0] + np.arange(n_new) * dt
    t_src = np.clip(t[0] + (t_new - t[0]) / factor, t[0], t[-1])   # where each new row reads from
    out = pd.DataFrame(index=np.arange(n_new), columns=df.columns)
    for c in columns(df)["joint"]:
        out[c] = np.interp(t_src, t, df[c].to_numpy(dtype=float))
    out[TIME_COL] = t_new
    for c in columns(df)["meta"]:
        out[c] = 0
    return _renumber(out.astype({c: float for c in columns(df)["joint"] + [TIME_COL]}), df)


def time_shift(df: pd.DataFrame, max_seconds: float = 0.5, rng=None) -> pd.DataFrame:
    """Trim up to max_seconds of idle time at the start and at the end.
    Never trims a frame where the hand is closed; timestamps restart at the original start."""
    r = _rng(rng)
    n = len(df)
    max_rows = int(max_seconds / _dt(df))
    closed = np.flatnonzero(_hand_closed_mask(df))
    room_start = closed[0] if len(closed) else n // 4      # rows before the hand first closes
    room_end = (n - 1 - closed[-1]) if len(closed) else n // 4
    cut_a = int(r.integers(0, max(1, min(max_rows, room_start - 1)) + 1))
    cut_b = int(r.integers(0, max(1, min(max_rows, room_end - 1)) + 1))
    out = df.iloc[cut_a:n - cut_b].copy()
    out[TIME_COL] = out[TIME_COL] - out[TIME_COL].iloc[0] + df[TIME_COL].iloc[0]
    return _renumber(out, df)


def magnitude_scale(df: pd.DataFrame, low: float = 0.95, high: float = 1.05, rng=None) -> pd.DataFrame:
    """Scale arm motion around each joint's mean by one factor (state and action of the
    same joint together, so command-following error stays consistent). Hand channels are
    left alone: how far the fingers close is itself a success/fail clue."""
    r = _rng(rng)
    factor = float(r.uniform(low, high))
    out = df.copy()
    cols = columns(df)
    for c in [c for c in cols["arm"] if c.startswith(STATE_PREFIXES)]:
        center = float(df[c].mean())
        partner = ACTION_PREFIX + _strip(c)
        out[c] = center + (df[c].to_numpy(dtype=float) - center) * factor
        if partner in df:
            out[partner] = center + (df[partner].to_numpy(dtype=float) - center) * factor
    return _renumber(out, df)


# ---------------------------------------------------------------- combining
def augment(df: pd.DataFrame, k: int, rng=None) -> list[pd.DataFrame]:
    """Return k randomly augmented copies of one episode.
    Each copy: maybe time_shift, maybe speed_change, maybe magnitude_scale (each 50%),
    then always a little jitter. Every copy is validated before it is returned."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a non-negative integer")
    r = _rng(rng)
    copies = []
    for _ in range(k):
        out = df.reset_index(drop=True)
        if r.random() < 0.5:
            out = time_shift(out, rng=r)
        if r.random() < 0.5:
            out = speed_change(out, rng=r)
        if r.random() < 0.5:
            out = magnitude_scale(out, rng=r)
        out = jitter(out, rng=r)
        validate_episode(out, df)
        copies.append(out)
    return copies


def augment_training_set(episodes: dict, labels: dict, train_ids: list, k: int, seed: int = RANDOM_STATE):
    """Augment only train_ids. Returns (episodes, labels, groups) where groups
    maps every (new) id to its ORIGINAL episode id, for GroupKFold.

    The result contains ONLY the training episodes (originals + k copies each),
    so nothing outside train_ids can leak in. Copies are named '<id>_aug<j>'."""
    r = np.random.default_rng(seed)
    out_eps, out_labels, groups = {}, {}, {}
    for eid in train_ids:
        if eid not in episodes:
            raise KeyError(f"training id {eid!r} not in episodes")
        if labels.get(eid) is None:
            raise ValueError(f"training id {eid!r} has no label; never augment unlabeled data")
        out_eps[eid], out_labels[eid], groups[eid] = episodes[eid], labels[eid], eid
        for j, copy in enumerate(augment(episodes[eid], k, rng=r)):
            new_id = f"{eid}_aug{j}"
            out_eps[new_id], out_labels[new_id], groups[new_id] = copy, labels[eid], eid
    return out_eps, out_labels, groups
