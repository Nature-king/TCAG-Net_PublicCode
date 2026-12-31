"""Training and deployment of the fixed symptom-informed extension."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from . import calibration as cal
from . import distillation, regression, transfer
from .data import read_evidence
from .inference import TCAGTaskRouter


def fit_calibration(index, x, b, r, folds):
    """Estimate calibration on participant-held-out training predictions."""
    u = np.full(len(b), np.nan)
    for a, v in folds:
        teacher = cal.learn(x[a], b[a])
        u[v] = cal.combine(r[v], cal.evaluate(x[v], teacher), b[a].mean())
    if not np.isfinite(u).all() or len(index) != len(u):
        raise ValueError("Incomplete cross-fit")
    model = LogisticRegression(C=1.0, random_state=42, max_iter=2000).fit(
        cal.odds(u)[:, None], b
    )
    return dict(
        prior=float(b.mean()),
        original=cal.learn(x, b),
        P=dict(bias=float(model.intercept_[0]), w=model.coef_[0].tolist()),
    )


def fit(bundle, labels, evidence, alt, seeds, config, device, inner_epochs):
    ids = labels.index.to_numpy()
    y = labels.phq8_score.to_numpy()
    b = labels.phq8_binary.to_numpy()
    x = evidence.loc[ids].to_numpy()
    paired = np.isin(ids, alt.index)
    if not paired.any() or not set(alt.index) <= set(ids):
        raise ValueError("Alternate evidence must be a nonempty training subset")
    if np.bincount(b, minlength=2).min() < 8 or y.max() < 15:
        raise ValueError(
            "Need at least eight training examples per class and a score >=15"
        )
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(ids, b))
    raw = []
    nets = []
    for seed in seeds:
        r = np.full(len(ids), np.nan)
        for a, v in folds:
            values = distillation.one(
                bundle,
                ids[a],
                ids[v],
                seed,
                evidence,
                labels.phq8_binary,
                config,
                device,
                inner_epochs,
            )
            r[v] = values.loc[ids[v]]
        raw.append(r)
        nets.append(fit_calibration(ids, x, b, r, folds))
    return dict(
        seeds=list(seeds),
        nets=nets,
        tail=cal.parameters(x, y),
        regression=regression.train(evidence, alt, labels, ids),
        asr=transfer.fit_asr(x, alt.loc[ids[paired]].to_numpy(), b, raw, paired),
    )


def fit_optional_bridge(folder, labels, evidence):
    ids = labels.index
    second = read_evidence(folder / "second.csv", ids).values
    items = pd.read_csv(folder / "items.csv", index_col="participant_id")
    if (
        not items.index.is_unique
        or set(items.index) != set(ids)
        or list(items) != [f"i{j}" for j in range(1, 9)]
    ):
        raise ValueError("Expected eight item columns in training participants")
    items = items.loc[ids].to_numpy(float)
    anchors = np.load(folder / "anchors.npy", allow_pickle=False)
    if (
        not np.isfinite(anchors).all()
        or not (np.isnan(items) | np.isin(items, [0, 1, 2, 3])).all()
    ):
        raise ValueError("Invalid item or anchor data")
    return transfer.fit_bridge(
        evidence.loc[ids].values,
        second,
        labels.phq8_score.to_numpy(),
        items,
        transfer.reliability(anchors),
    )


def decide(r, p):
    return (p >= 0.50) | ((r >= 0.55) & (p >= 0.20))


def predict(raw, scores, x, state, mode="clean", second=None):
    """Arrays use seed x participant, evidence uses participant x nine."""
    raw, scores, x = map(lambda a: np.asarray(a, dtype=float), (raw, scores, x))
    if (
        raw.shape != (len(state["nets"]), len(x))
        or scores.shape != raw.shape
        or x.shape != (len(x), 9)
    ):
        raise ValueError("Mismatched seed or participant counts")
    if (
        not all(np.isfinite(a).all() for a in (x, raw, scores))
        or (raw < 0).any()
        or (raw > 1).any()
        or (x < 0).any()
        or (x > 3.00001).any()
    ):
        raise ValueError("Invalid branch predictions or evidence")
    probs = []
    for a, net in zip(raw, state["nets"], strict=True):
        u = cal.combine(a, cal.evaluate(x, net["original"]), net["prior"])
        probs.append(cal.evaluate(cal.odds(u)[:, None], net["P"]))
    r = raw.mean(0)
    p = np.mean(probs, axis=0)
    q = scores.mean(0)
    h = np.array(
        [
            cal.adjust(state["tail"], z, y).mean()
            for z, y in zip(x, scores.T, strict=True)
        ]
    )
    cues = regression.signals(x, state["regression"])
    mixed = q + p * (h - q)
    s = np.clip(mixed + (cues["ridge"] - mixed) / 3 + p * cues["up"], 0, 24)
    c = decide(r, p)
    if mode == "asr":
        c = c & ~transfer.veto(x, raw, state["asr"], p, s)
    elif mode == "bridge":
        z = np.asarray(second, dtype=float)
        if (
            z.shape != x.shape
            or not np.isfinite(z).all()
            or (z < 0).any()
            or (z > 3.00001).any()
            or "bridge" not in state
        ):
            raise ValueError(
                "The bilingual route needs a fitted bridge and a second prompt"
            )
        s = transfer.bridge(x, z, s, state["bridge"])
    elif mode != "clean":
        raise ValueError("Unknown input mode")
    return dict(raw=r, calibrated=p, positive=c.astype(int), score=s)


class Predictor:
    """Load trusted, locally trained artifacts. Inputs are unnormalized segment features."""

    def __init__(self, folder, device="cpu"):
        path = Path(folder)
        self.state = json.loads((path / "state.json").read_text(encoding="utf8"))
        pairs = {
            s: tuple(path / k / f"seed{s}" / "best_model.pt" for k in ("M", "MIL"))
            for s in self.state["seeds"]
        }
        with np.load(path / "stats.npz", allow_pickle=False) as d:
            stats = [
                (d[k + "_mu"], d[k + "_sd"])
                for k in ("text", "audio", "visual", "evidence")
            ]
        self.model = TCAGTaskRouter(pairs, stats, device)

    def predict(self, text, audio, visual, evidence, mode="clean", second=None):
        v = self.model.predict(text, audio, visual, evidence)
        out = predict(
            np.asarray(v["seed_probabilities"])[:, None],
            np.asarray(v["seed_scores"])[:, None],
            np.asarray(evidence)[None, :],
            self.state,
            mode,
            None if second is None else np.asarray(second)[None, :],
        )
        return {k: a[0].item() for k, a in out.items()}
