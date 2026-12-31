"""Source regressors for the X score correction."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def two(x):
    return np.column_stack((x[:, :8].mean(1), x[:, 8]))


def fit(x, y, w=None, ridge=None):
    if len(np.unique(y)) == 1:
        return dict(constant=float(y[0]))
    norm = StandardScaler().fit(x, sample_weight=w)
    est = (
        Ridge(alpha=ridge)
        if ridge is not None
        else LogisticRegression(C=0.5, random_state=42, max_iter=2000)
    )
    est.fit(norm.transform(x), y, sample_weight=w)
    coef = est.coef_.reshape(-1) / norm.scale_
    return dict(
        bias=float(np.ravel(est.intercept_)[0] - coef @ norm.mean_), coef=coef.tolist()
    )


def apply(x, m, linear=False):
    if "constant" in m:
        return np.full(len(x), m["constant"])
    v = x @ np.array(m["coef"]) + m["bias"]
    return v if linear else expit(v)


def train(clean, alternate, labels, tr):
    paired = np.intersect1d(tr, alternate.index)
    b = labels.loc[paired].phq8_binary.values
    x = np.vstack([clean.loc[tr].values, alternate.loc[paired].values])
    y = labels.loc[np.r_[tr, paired]].phq8_score.values
    w = np.r_[np.where(np.isin(tr, paired), 0.5, 1.0), np.full(len(paired), 0.5)]
    assert sum(w) == len(tr)
    tests = [y >= v for v in [10, 12, 15, 18]] + [y < 5]
    return dict(
        pi=float(b.mean()),
        classifiers=[fit(two(z.loc[paired].values), b) for z in (clean, alternate)],
        models=[fit(x, v, w) for v in tests],
        priors=[float(np.average(v, weights=w)) for v in tests],
        ridge=fit(two(x), y, w, 0.1 * len(tr)),
    )


def signals(x, params):
    prob = np.column_stack([apply(x, z) for z in params["models"]])
    prob[:, :4] = np.minimum.accumulate(prob[:, :4], axis=1)
    prior = np.array(params["priors"])
    excess = np.maximum(0, (prob - prior) / (1 - prior))
    return dict(
        t=np.mean([apply(two(x), z) for z in params["classifiers"]], axis=0),
        pi=np.repeat(params["pi"], len(x)),
        up=np.minimum(3.0, excess[:, :4] @ np.array([2, 3, 3, 6])) * prob[:, 0],
        down=2 * excess[:, 4],
        ridge=apply(two(x), params["ridge"], True).clip(0, 24),
    )
