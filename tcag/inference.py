"""Frozen X branch prediction from user-trained checkpoints."""

import numpy as np
import torch
from torch import nn

from .mil import TCAGMIL
from .segment import TCAGFusionV2


class EvidenceProjection(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.base = original
        self.extra = nn.Parameter(torch.zeros(original.out_features, 9))

    def forward(self, x):
        return self.base(x[..., :384]) + nn.functional.linear(
            x[..., 384:] * (384 / 9) ** 0.5, self.extra
        )


class TCAGTaskRouter:
    """Fixed pairing of distilled M and evidence-conditioned MIL. No additional learned weight."""

    def __init__(self, pairs, stats, device="cpu"):
        self.device = torch.device(device)
        self.pairs = []
        self.stats = [
            tuple(np.array(v, dtype="float32", copy=True).reshape(-1) for v in stat)
            for stat in stats
        ]
        if len(self.stats) != 4:
            raise ValueError("Four input transforms required")
        for (mu, sd), width in zip(self.stats, (384, 402, 885, 9)):
            if (
                len(mu) != width
                or len(sd) != width
                or not np.isfinite([mu, sd]).all()
                or np.any(sd <= 0)
            ):
                raise ValueError("Invalid normalization parameters")
        for seed, (a, b) in pairs.items():
            m = TCAGFusionV2(
                384, 402, 885, hidden_dim=256, aux_scale=0.01, fusion="text_gating"
            )
            mil = TCAGMIL(
                384, 402, 885, hidden_dim=256, aux_scale=0.01, fusion="text_gating"
            )
            mil.text_encoder.net[0] = EvidenceProjection(mil.text_encoder.net[0])
            for net, file in [(m, a), (mil, b)]:
                state = torch.load(file, map_location="cpu", weights_only=True)
                settings = state["args"]
                if (
                    settings["seed"],
                    settings["threshold"],
                    settings["fusion"],
                    settings["aux_scale"],
                ) != (seed, 0.55, "text_gating", 0.01):
                    raise ValueError("Unexpected training settings")
                net.load_state_dict(state["model_state_dict"], strict=True)
                net.eval().to(self.device)
            self.pairs.append((m, mil))
        if not self.pairs:
            raise ValueError("At least one pair is required")

    @property
    def nparams(self):
        return sum(
            p.numel() for pair in self.pairs for net in pair for p in net.parameters()
        )

    def predict(self, text, audio, visual, evidence):
        arr = [np.asarray(v, dtype="float32") for v in [text, audio, visual, evidence]]
        if arr[-1].shape != (9,) or np.any((arr[-1] < 0) | (arr[-1] > 3.00001)):
            raise ValueError("Expected 9 evidence values in [0,3]")
        if arr[0].ndim != 2 or len(arr[0]) == 0:
            raise ValueError("At least one segment is required")
        for x, w in zip(arr[:3], (384, 402, 885)):
            if x.shape != (len(arr[0]), w):
                raise ValueError("Segment alignment or width mismatch")
        if any(not np.isfinite(x).all() for x in arr):
            raise ValueError("Missing or nonfinite data")
        return self._forward(*[(a - mu) / sd for a, (mu, sd) in zip(arr, self.stats)])

    @torch.inference_mode()
    def _forward(self, text, audio, visual, evidence):
        t, a, v, e = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in [text, audio, visual, evidence]
        ]
        ext = torch.cat((t, e.reshape(1, 9).expand(len(t), -1)), dim=1)
        mask = torch.ones(1, len(t), device=self.device)
        probs = []
        scores = []
        for m, mil in self.pairs:
            logit = m(t, a, v)[1]
            score = mil(ext.unsqueeze(0), a.unsqueeze(0), v.unsqueeze(0), mask)[0]
            probs.append(logit.sigmoid().mean().item())
            scores.append(score.item())
        p = float(np.mean(probs))
        s = float(np.mean(scores))
        if not np.isfinite([p, s]).all():
            raise ValueError("Invalid network output")
        return dict(
            probability=p,
            positive=int(p >= 0.55),
            score=s,
            seed_probabilities=probs,
            seed_scores=scores,
        )
