"""Fivefold evidence teacher and inner M fits restricted to training participants."""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import segment as m
from .inference import EvidenceProjection
from .mil import TCAGMIL


class SymptomMIL(TCAGMIL):
    def __init__(self, text_dim, audio_dim, visual_dim, **kwargs):
        if text_dim != 393:
            raise ValueError("Expected 384 text and 9 evidence features")
        super().__init__(384, audio_dim, visual_dim, **kwargs)
        self.text_encoder.net[0] = EvidenceProjection(self.text_encoder.net[0])


def teacher(tr, evidence, labels):
    x = evidence.loc[tr].to_numpy(dtype="float32")
    y = labels.loc[tr].to_numpy()
    p = np.full(len(y), np.nan)
    for a, b in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(tr, y):
        assert not set(tr[a]) & set(tr[b]) and np.isnan(p[b]).all()
        scaler = StandardScaler().fit(x[a])
        net = LogisticRegression(C=0.1, max_iter=2000, random_state=42)
        p[b] = net.fit(scaler.transform(x[a]), y[a]).predict_proba(
            scaler.transform(x[b])
        )[:, 1]
    assert np.isfinite(p).all() and len(set(tr)) == len(y)
    return dict(zip(tr, (p + y) / 2))


class SoftBatches:
    def __init__(self, dataloader, pids, probs):
        self.data = dataloader
        self.pids = pids
        self.probs = probs

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        for batch in self.data:
            ids = self.pids[batch["row_idx"].cpu().numpy()]
            old = batch["y_cls"]
            new = torch.tensor(
                [self.probs[int(i)] for i in ids], dtype=old.dtype
            ).reshape_as(old)
            assert torch.all((new >= 0.5) == (old > 0.5))
            yield dict(batch, y_cls=new)


def one(bundle, tr, val, s, evidence, labels, args, device, epochs):
    m.set_seed(s)
    pid = bundle.index.participant_id.values
    train = np.isin(pid, tr)
    test = np.isin(pid, val)
    assert not set(tr) & set(val)
    z = m.apply_normalizer(bundle, m.fit_normalizer(bundle, train))
    soft = teacher(tr, evidence, labels)
    assert (
        args["reg_loss"] == "mse"
        and args["batch_size"] == 64
        and args["task"] == "multi"
    )
    model = m.TCAGFusionV2(
        384,
        402,
        885,
        **{
            k: args[k]
            for k in [
                "hidden_dim",
                "fusion",
                "aux_scale",
                "text_dropout",
                "audio_dropout",
                "visual_dropout",
                "fusion_dropout",
                "modality_dropout",
                "audio_drop_prob",
                "visual_drop_prob",
            ]
        },
    ).to(device)
    opt = m.build_optimizer(
        model=model, lr=args["lr"], weight_decay=args["weight_decay"]
    )

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    x = [gpu(a[train]) for a in (z.text, z.audio, z.visual)]
    y = gpu(z.y_reg[train]).flatten()
    h = z.y_cls[train].reshape(-1)
    target = np.array([soft[i] for i in pid[train]])
    assert np.all((target >= h * 0.5) & (target <= h * 0.5 + 0.5))
    b = gpu(
        np.where(
            h == 0,
            np.minimum(target, np.nextafter(np.float32(0.5), np.float32(0))),
            target,
        )
    )
    assert np.array_equal(b.cpu().numpy() >= 0.5, h > 0)
    pos = gpu([(h == 0).sum() / (h == 1).sum()])
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=pos)
    model.train()
    for ep in range(epochs):
        for ix in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            u, v, _ = model(*(t[ix] for t in x))
            cost = (u.flatten() - y[ix]).square().mean() + args["alpha_cls"] * loss(
                v.flatten(), b[ix]
            )
            cost.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
    model.eval()
    with torch.no_grad():
        prob = (
            model(*(gpu(a[test]) for a in (z.text, z.audio, z.visual)))[1]
            .sigmoid()
            .flatten()
            .cpu()
            .numpy()
        )
    result = pd.Series(prob, index=pid[test]).groupby(level=0).mean()
    assert set(result.index) == set(val) and np.isfinite(result).all()
    return result
