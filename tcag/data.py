"""Validate private arrays before creating any runs."""

from pathlib import Path

import numpy as np
import pandas as pd

MODALITIES = {"text": 384, "audio": 402, "visual": 885}
KEYS = ["participant_id", "segment_id", "split"]
EVIDENCE = [f"e{i}" for i in range(1, 10)]


def read_evidence(file, ids=None):
    df = pd.read_csv(file)
    if list(df) != ["participant_id", *EVIDENCE] or not df.participant_id.is_unique:
        raise ValueError(
            "Expected one row per participant and columns participant_id,e1,...,e9"
        )
    df = df.set_index("participant_id")
    if not pd.api.types.is_integer_dtype(df.index.dtype):
        raise ValueError("Use integer participant IDs")
    if ids is not None:
        if set(ids) != set(df.index):
            raise ValueError("Evidence and participant sets differ")
        df = df.loc[ids]
    x = df.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any() or (x > 3.00001).any():
        raise ValueError("Evidence must lie in [0,3]")
    return df.astype(float)


def validate(folder):
    frame = pd.read_csv(folder / "feature_index.csv", usecols=KEYS)
    if frame.isna().any().any() or set(frame.split) != {"train", "dev", "test"}:
        raise ValueError("Require nonempty train, dev, test splits and complete keys")
    if not pd.api.types.is_integer_dtype(frame.participant_id):
        raise ValueError("Use integer participant IDs")
    if frame.duplicated(KEYS[:2]).any():
        raise ValueError("Repeated segment key")
    if frame.groupby("participant_id").split.nunique().max() != 1:
        raise ValueError("Participant leakage between splits")
    n = len(frame)
    for key, d in MODALITIES.items():
        x = np.load(folder / f"{key}_features.npy", mmap_mode="r", allow_pickle=False)
        if (
            x.shape != (n, d)
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x.astype(np.float32)).all()
        ):
            raise ValueError(f"Expected finite {key} features of shape {(n, d)}")
    for name, col, limit in [("cls", "phq8_binary", 1), ("reg", "phq8_score", 24)]:
        a = np.load(folder / f"labels_{name}.npy", allow_pickle=False)
        if (
            a.shape != (n,)
            or a.dtype.kind not in "fiub"
            or not np.isin(a, np.arange(limit + 1)).all()
        ):
            raise ValueError(f"Invalid {name} labels")
        frame[col] = a.astype(int)
        if frame.groupby("participant_id")[col].nunique().max() != 1:
            raise ValueError("Inconsistent segment labels")
    if frame.loc[frame.split == "train", "phq8_binary"].nunique() != 2:
        raise ValueError("Both training classes are required")
    return frame


def synthetic(folder: Path):
    """Generated at runtime. Shapes mirror the research inputs."""
    rng = np.random.default_rng(42)
    ids = np.arange(40)
    y = np.tile([1, 11, 4, 16, 8, 20, 7, 12], 5)
    counts = rng.integers(2, 5, size=len(ids))
    frame = pd.DataFrame(
        {
            "participant_id": np.repeat(ids, counts),
            "segment_id": np.concatenate([np.arange(n) for n in counts]),
            "split": np.repeat(["train"] * 24 + ["dev"] * 8 + ["test"] * 8, counts),
        }
    )
    frame.to_csv(folder / "feature_index.csv", index=False)
    for k, d in MODALITIES.items():
        np.save(
            folder / f"{k}_features.npy",
            rng.normal(size=(len(frame), d)).astype("float32"),
        )
    np.save(folder / "labels_reg.npy", np.repeat(y, counts))
    np.save(folder / "labels_cls.npy", np.repeat((y >= 10).astype(int), counts))
    for name, idx in [("evidence", ids), ("alternate", ids[:20])]:
        ev = pd.DataFrame(rng.uniform(0, 3, (len(idx), 9)), columns=EVIDENCE, index=idx)
        ev.to_csv(folder / (name + ".csv"), index_label="participant_id")
