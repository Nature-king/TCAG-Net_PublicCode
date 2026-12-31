"""Fixed ASR veto and bilingual score adjustment. Fit on source data only."""

import numpy as np

from .regression import apply, fit, two


def asr_design(x, r):
    items = x[:, :8]
    return np.c_[two(x), (items >= 1.5).mean(1), items.max(1), r]


def fit_asr(x, xalt, b, raw, paired):
    z = np.vstack([x, xalt])
    w = np.r_[np.where(paired, 0.5, 1.0), np.full(len(xalt), 0.5)]
    risk = [
        fit(asr_design(z, np.r_[r, r[paired]]), np.r_[b, b[paired]], w) for r in raw
    ]
    return dict(pi=float(b.mean()), risk=risk)


def veto(x, rs, state, p, s):
    support = np.mean(
        [
            apply(asr_design(x, r), model)
            for r, model in zip(rs, state["risk"], strict=True)
        ],
        axis=0,
    )
    return (p < 0.3) & (s < 10) & (support < state["pi"])


def reliability(pairs):
    """Two prompts, paired examples, two languages, nine evidence values."""
    if (
        pairs.ndim != 4
        or pairs.shape[0] != 2
        or pairs.shape[2:] != (2, 9)
        or len(pairs[0]) == 0
    ):
        raise ValueError("Expected shape (2, n, 2, 9)")
    w = 1 / (0.25 + abs(pairs[:, :, 0] - pairs[:, :, 1]).mean(1))
    return 0.5 * w / w.sum(0) + 0.25


def represent(x, z, w):
    avg = x * w[0] + z * w[1]
    both = np.minimum(x, z)
    desc = np.c_[two(avg), two(both), (avg[:, :8] >= 1.5).mean(1), abs(x - z).mean(1)]
    return avg, both, desc


def item_input(avg, both, i):
    return np.c_[avg[:, i], both[:, i], two(avg)]


def fit_bridge(x, z, y, items, w):
    avg, both, desc = represent(x, z, w)
    active = y >= 10
    nets = []
    for i in range(8):
        design = item_input(avg, both, i)
        ok = np.isfinite(items[:, i])
        if not ok.any():
            raise ValueError("Each item needs at least one observed label")
        nets.append([fit(design[ok], items[ok, i] >= cut) for cut in (1, 2, 3)])
    prior = float((y[active] >= 15).mean())
    if not 0 < prior < 1:
        raise ValueError("Both moderate and high scores required")
    return dict(
        base=dict(
            weight=w.tolist(),
            R=fit(two(avg), y, ridge=0.1 * len(y)),
            event=fit(two(avg), active),
        ),
        ordinal=nets,
        ten=fit(desc, active),
        tail=fit(desc[active], y[active] >= 15),
        prior=prior,
    )


def bridge(x, z, s, state):
    base = state["base"]
    avg, both, desc = represent(x, z, np.asarray(base["weight"]))
    ridge = apply(two(avg), base["R"], True)
    event = apply(two(avg), base["event"])
    delta = (
        np.clip((7 - s) / 2, 0, 1) * np.minimum(0, ridge - s) * 0.25
        + np.clip((s - 8) / 2, 0, 1) * np.maximum(0, event - 0.45) * 2.5
    )
    t = np.clip(s + np.clip(delta, -1.5, 1.5), 0, 24)
    estimates = []
    for i, nets in enumerate(state["ordinal"]):
        design = item_input(avg, both, i)
        estimates.append(
            np.minimum.accumulate(
                np.stack([apply(design, m) for m in nets]), axis=0
            ).sum(0)
        )
    shift = np.clip((np.stack(estimates).sum(0) - t) / 3, -1.5, 1.5)
    ten = apply(desc, state["ten"])
    tail = apply(desc, state["tail"])
    prior = state["prior"]
    strength = np.clip((ten - 0.35) / 0.35, 0, 1)
    item = np.where(shift < 0, shift * (1 - strength), shift) * np.exp(
        -abs(x - z).mean(1)
    )
    lift = (
        1.75
        * np.clip((tail - prior) / (1 - prior), 0, 1)
        * ten
        * np.clip((s - 7) / 3, 0, 1)
    )
    penalty = np.maximum(t - s, 0) * np.clip((prior - tail) / prior, 0, 1)
    return np.clip(t + item - penalty + lift, 0, 24)
