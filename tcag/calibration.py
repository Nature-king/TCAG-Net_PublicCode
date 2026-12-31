"""Source-only logistic calibration and high-score adjustment."""

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def learn(x, b, C=0.1):
    if len(np.unique(b)) == 1:
        return {"constant": float(np.mean(b))}
    sc = StandardScaler().fit(x)
    net = LogisticRegression(C=C, max_iter=2000, random_state=42).fit(
        sc.transform(x), b
    )
    w = net.coef_[0] / sc.scale_
    return {"bias": float(net.intercept_[0] - w @ sc.mean_), "w": w.tolist()}


def evaluate(x, net):
    if "constant" in net:
        return np.full(len(x), net["constant"])
    return expit(np.asarray(x) @ net["w"] + net["bias"])


def odds(p):
    return logit(np.clip(p, 1.0e-7, 1 - 1.0e-7))


def combine(m, t, prior):
    return expit(0.5 * (odds(m) + odds(t) - odds(prior) + odds(0.55)))


def parameters(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(x)
    z = sc.transform(x)
    out = dict(
        mu=sc.mean_.tolist(),
        sd=sc.scale_.tolist(),
        prior=float((y >= 15).mean()),
        tail=float(y[y >= 15].mean()),
    )
    for cut in [10, 15]:
        reg = LogisticRegression(C=0.1, max_iter=2000, random_state=42).fit(z, y >= cut)
        out[str(cut)] = [float(reg.intercept_[0]), *reg.coef_[0].tolist()]
    return out


def adjust(params, evidence, scores):
    x = np.asarray(evidence, dtype=float)
    if (
        x.shape != (9,)
        or not np.isfinite(x).all()
        or x.min() < -1e-5
        or x.max() > 3.00001
    ):
        raise ValueError("Expected nine frozen Qwen evidence scores.")
    z = np.r_[1.0, (x - params["mu"]) / params["sd"]]
    support = expit(z @ params["10"])
    tail = expit(z @ params["15"])
    w = max(0, (tail - params["prior"]) / (1 - params["prior"]))
    scores = np.asarray(scores, float)
    return scores + support * np.minimum(
        4.0, w * np.maximum(params["tail"] - scores, 0)
    )
