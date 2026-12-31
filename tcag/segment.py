import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else 0.0


def binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc = _safe_div(tp + tn, len(y_true))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    return {
        "ACC": acc,
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(float)
    y_pred = np.asarray(y_pred).astype(float)

    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    return {
        "RMSE": rmse,
        "MAE": mae,
    }


def combined_metrics(
    y_reg_true: np.ndarray,
    y_reg_pred: np.ndarray,
    y_cls_true: np.ndarray,
    y_cls_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    out = {}
    out.update(regression_metrics(y_reg_true, y_reg_pred))
    out.update(binary_metrics(y_cls_true, y_cls_prob, threshold=threshold))
    return out


def participant_aggregate(pred_df: pd.DataFrame) -> pd.DataFrame:
    agg = pred_df.groupby("participant_id", as_index=False).agg(
        split=("split", "first"),
        y_reg=("y_reg", "first"),
        y_cls=("y_cls", "first"),
        reg_pred=("reg_pred", "mean"),
        cls_prob=("cls_prob", "mean"),
        n_segments=("segment_id", "count"),
    )
    return agg


def evaluate_prediction_df(
    pred_df: pd.DataFrame, threshold: float = 0.5
) -> Dict[str, Dict[str, float]]:
    seg_metrics = combined_metrics(
        pred_df["y_reg"].values,
        pred_df["reg_pred"].values,
        pred_df["y_cls"].values,
        pred_df["cls_prob"].values,
        threshold=threshold,
    )

    part_df = participant_aggregate(pred_df)

    part_metrics = combined_metrics(
        part_df["y_reg"].values,
        part_df["reg_pred"].values,
        part_df["y_cls"].values,
        part_df["cls_prob"].values,
        threshold=threshold,
    )

    return {
        "segment": seg_metrics,
        "participant": part_metrics,
    }


def metric_for_monitor(
    metrics: Dict[str, Dict[str, float]], monitor: str, task: str = "multi"
) -> float:
    pm = metrics["participant"]

    # In classification-only mode, always use participant F1 for early stopping.
    # Regression head is still evaluated for compatibility, but not optimized.
    if task == "cls_only":
        return pm["F1"]

    if monitor == "participant_f1":
        return pm["F1"]

    if monitor == "participant_rmse":
        return -pm["RMSE"]

    if monitor == "participant_mae":
        return -pm["MAE"]

    if monitor == "hybrid":
        return pm["F1"] - 0.05 * pm["RMSE"]

    raise ValueError(f"Unknown monitor: {monitor}")


def format_metrics(prefix: str, metrics: Dict[str, float]) -> str:
    return (
        f"{prefix} "
        f"RMSE={metrics['RMSE']:.4f} "
        f"MAE={metrics['MAE']:.4f} "
        f"ACC={metrics['ACC']:.4f} "
        f"F1={metrics['F1']:.4f} "
        f"P={metrics['Precision']:.4f} "
        f"R={metrics['Recall']:.4f}"
    )


@dataclass
class FeatureBundle:
    text: np.ndarray
    audio: np.ndarray
    visual: np.ndarray
    y_reg: np.ndarray
    y_cls: np.ndarray
    index: pd.DataFrame


def load_features(features_dir: Path) -> FeatureBundle:
    text_path = features_dir / "text_features.npy"
    audio_path = features_dir / "audio_features.npy"
    visual_path = features_dir / "visual_features.npy"
    y_reg_path = features_dir / "labels_reg.npy"
    y_cls_path = features_dir / "labels_cls.npy"
    index_path = features_dir / "feature_index.csv"

    required = [text_path, audio_path, visual_path, y_reg_path, y_cls_path, index_path]
    missing = [str(p) for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required feature files:\n" + "\n".join(missing)
        )

    text = np.load(text_path).astype(np.float32)
    audio = np.load(audio_path).astype(np.float32)
    visual = np.load(visual_path).astype(np.float32)
    y_reg = np.load(y_reg_path).astype(np.float32)
    y_cls = np.load(y_cls_path).astype(np.float32)
    index = pd.read_csv(index_path)

    n = len(index)

    for name, arr in [
        ("text", text),
        ("audio", audio),
        ("visual", visual),
        ("labels_reg", y_reg),
        ("labels_cls", y_cls),
    ]:
        if len(arr) != n:
            raise ValueError(
                f"Length mismatch: {name} has {len(arr)} rows, feature_index has {n} rows."
            )

    if "split" not in index.columns:
        raise ValueError("feature_index.csv must contain a 'split' column.")

    if "participant_id" not in index.columns:
        raise ValueError("feature_index.csv must contain a 'participant_id' column.")

    if "segment_id" not in index.columns:
        index["segment_id"] = np.arange(n)

    text = np.nan_to_num(text, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    visual = np.nan_to_num(visual, nan=0.0, posinf=0.0, neginf=0.0)

    return FeatureBundle(
        text=text,
        audio=audio,
        visual=visual,
        y_reg=y_reg,
        y_cls=y_cls,
        index=index,
    )


@dataclass
class Normalizer:
    text_mean: np.ndarray
    text_std: np.ndarray
    audio_mean: np.ndarray
    audio_std: np.ndarray
    visual_mean: np.ndarray
    visual_std: np.ndarray


def fit_normalizer(bundle: FeatureBundle, train_mask: np.ndarray) -> Normalizer:
    def _fit(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = x[train_mask].mean(axis=0, keepdims=True).astype(np.float32)
        std = x[train_mask].std(axis=0, keepdims=True).astype(np.float32)
        std[std < 1e-6] = 1.0
        return mean, std

    text_mean, text_std = _fit(bundle.text)
    audio_mean, audio_std = _fit(bundle.audio)
    visual_mean, visual_std = _fit(bundle.visual)

    return Normalizer(
        text_mean=text_mean,
        text_std=text_std,
        audio_mean=audio_mean,
        audio_std=audio_std,
        visual_mean=visual_mean,
        visual_std=visual_std,
    )


def apply_normalizer(bundle: FeatureBundle, norm: Normalizer) -> FeatureBundle:
    text = (bundle.text - norm.text_mean) / norm.text_std
    audio = (bundle.audio - norm.audio_mean) / norm.audio_std
    visual = (bundle.visual - norm.visual_mean) / norm.visual_std

    text = np.nan_to_num(text, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    visual = np.nan_to_num(visual, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return FeatureBundle(
        text=text,
        audio=audio,
        visual=visual,
        y_reg=bundle.y_reg,
        y_cls=bundle.y_cls,
        index=bundle.index.copy(),
    )


class TriModalDataset(Dataset):
    def __init__(self, bundle: FeatureBundle, indices: np.ndarray):
        self.bundle = bundle
        self.indices = np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        idx = int(self.indices[item])

        return {
            "text": torch.from_numpy(self.bundle.text[idx]),
            "audio": torch.from_numpy(self.bundle.audio[idx]),
            "visual": torch.from_numpy(self.bundle.visual[idx]),
            "y_reg": torch.tensor(self.bundle.y_reg[idx], dtype=torch.float32),
            "y_cls": torch.tensor(self.bundle.y_cls[idx], dtype=torch.float32),
            "row_idx": torch.tensor(idx, dtype=torch.long),
        }


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TCAGFusionV2(nn.Module):
    def __init__(
        self,
        text_dim: int,
        audio_dim: int,
        visual_dim: int,
        hidden_dim: int = 256,
        fusion: str = "text_gating",
        aux_scale: float = 0.02,
        text_dropout: float = 0.2,
        audio_dropout: float = 0.3,
        visual_dropout: float = 0.4,
        fusion_dropout: float = 0.3,
        modality_dropout: bool = False,
        audio_drop_prob: float = 0.1,
        visual_drop_prob: float = 0.2,
    ):
        super().__init__()

        self.fusion = fusion
        self.aux_scale = float(aux_scale)
        self.modality_dropout = bool(modality_dropout)
        self.audio_drop_prob = float(audio_drop_prob)
        self.visual_drop_prob = float(visual_drop_prob)

        self.text_encoder = ModalityEncoder(text_dim, hidden_dim, text_dropout)
        self.audio_encoder = ModalityEncoder(audio_dim, hidden_dim, audio_dropout)
        self.visual_encoder = ModalityEncoder(visual_dim, hidden_dim, visual_dropout)

        self.fusion_dropout = nn.Dropout(fusion_dropout)

        if fusion == "concat":
            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(fusion_dropout),
            )

        elif fusion == "gating":
            self.softmax_gate = nn.Linear(hidden_dim * 3, 3)

        elif fusion == "text_gating":
            self.aux_gate = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.ReLU(),
                nn.Dropout(fusion_dropout),
                nn.Linear(hidden_dim, 2),
            )

        elif fusion in ["average", "text_only"]:
            pass

        else:
            raise ValueError(f"Unknown fusion type: {fusion}")

        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _apply_modality_dropout(
        self,
        fa: torch.Tensor,
        fv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training or not self.modality_dropout:
            return fa, fv

        if torch.rand((), device=fa.device).item() < self.audio_drop_prob:
            fa = torch.zeros_like(fa)

        if torch.rand((), device=fv.device).item() < self.visual_drop_prob:
            fv = torch.zeros_like(fv)

        return fa, fv

    def forward(
        self,
        text: torch.Tensor,
        audio: torch.Tensor,
        visual: torch.Tensor,
    ):
        ft = self.text_encoder(text)
        fa = self.audio_encoder(audio)
        fv = self.visual_encoder(visual)

        fa, fv = self._apply_modality_dropout(fa, fv)

        aux = {}

        if self.fusion == "text_only":
            fused = ft

        elif self.fusion == "concat":
            fused = self.fusion_proj(torch.cat([ft, fa, fv], dim=-1))

        elif self.fusion == "average":
            fused = (ft + fa + fv) / 3.0

        elif self.fusion == "gating":
            logits = self.softmax_gate(torch.cat([ft, fa, fv], dim=-1))
            weights = torch.softmax(logits, dim=-1)

            wt = weights[:, 0:1]
            wa = weights[:, 1:2]
            wv = weights[:, 2:3]

            fused = wt * ft + wa * fa + wv * fv

            aux["w_text"] = wt
            aux["w_audio"] = wa
            aux["w_visual"] = wv

        elif self.fusion == "text_gating":
            gate_logits = self.aux_gate(torch.cat([ft, fa, fv], dim=-1))
            gates = torch.sigmoid(gate_logits)

            wa = gates[:, 0:1]
            wv = gates[:, 1:2]

            fused = ft + self.aux_scale * (wa * fa + wv * fv)

            aux["w_audio"] = wa
            aux["w_visual"] = wv

        else:
            raise RuntimeError(f"Unsupported fusion: {self.fusion}")

        fused = self.fusion_dropout(fused)

        reg_pred = self.reg_head(fused).squeeze(-1)
        cls_logit = self.cls_head(fused).squeeze(-1)

        return reg_pred, cls_logit, aux


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        name_lower = name.lower()

        if (
            name_lower.endswith("bias")
            or "norm" in name_lower
            or "bn" in name_lower
            or "layernorm" in name_lower
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": decay_params,
                "weight_decay": weight_decay,
            },
            {
                "params": no_decay_params,
                "weight_decay": 0.0,
            },
        ],
        lr=lr,
    )

    return optimizer


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    bundle: FeatureBundle,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()

    all_rows = []
    all_reg = []
    all_prob = []

    for batch in loader:
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        visual = batch["visual"].to(device)

        reg_pred, cls_logit, _ = model(text, audio, visual)
        cls_prob = torch.sigmoid(cls_logit)

        all_rows.append(batch["row_idx"].cpu().numpy())
        all_reg.append(reg_pred.detach().cpu().numpy())
        all_prob.append(cls_prob.detach().cpu().numpy())

    row_idx = np.concatenate(all_rows)
    reg_pred = np.concatenate(all_reg)
    cls_prob = np.concatenate(all_prob)

    meta = bundle.index.iloc[row_idx].copy().reset_index(drop=True)

    out = pd.DataFrame(
        {
            "row_idx": row_idx,
            "participant_id": meta["participant_id"].values,
            "segment_id": meta["segment_id"].values,
            "split": meta["split"].values,
            "y_reg": bundle.y_reg[row_idx],
            "y_cls": bundle.y_cls[row_idx],
            "reg_pred": reg_pred,
            "cls_prob": cls_prob,
        }
    )

    for col in ["text_path", "audio_path", "visual_path", "gender"]:
        if col in meta.columns:
            out[col] = meta[col].values

    return out


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    reg_criterion: nn.Module,
    cls_criterion: nn.Module,
    device: torch.device,
    alpha_cls: float,
    gate_reg_beta: float,
    grad_clip: float,
    task: str = "multi",
) -> Dict[str, float]:
    model.train()

    total_loss = 0.0
    total_reg_loss = 0.0
    total_cls_loss = 0.0
    total_gate_reg = 0.0
    n_samples = 0

    for batch in loader:
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        visual = batch["visual"].to(device)
        y_reg = batch["y_reg"].to(device)
        y_cls = batch["y_cls"].to(device)

        optimizer.zero_grad(set_to_none=True)

        reg_pred, cls_logit, aux = model(text, audio, visual)

        reg_loss = reg_criterion(reg_pred, y_reg)
        cls_loss = cls_criterion(cls_logit, y_cls)

        if task == "cls_only":
            loss = alpha_cls * cls_loss
        else:
            loss = reg_loss + alpha_cls * cls_loss

        gate_reg = torch.tensor(0.0, device=device)

        if gate_reg_beta > 0 and isinstance(aux, dict):
            gate_terms = []

            if "w_audio" in aux:
                gate_terms.append(aux["w_audio"].mean())

            if "w_visual" in aux:
                gate_terms.append(aux["w_visual"].mean())

            if len(gate_terms) > 0:
                gate_reg = sum(gate_terms)
                loss = loss + gate_reg_beta * gate_reg

        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        bs = len(y_reg)
        n_samples += bs

        total_loss += float(loss.detach().cpu()) * bs
        total_reg_loss += float(reg_loss.detach().cpu()) * bs
        total_cls_loss += float(cls_loss.detach().cpu()) * bs
        total_gate_reg += float(gate_reg.detach().cpu()) * bs

    return {
        "loss": total_loss / max(n_samples, 1),
        "reg_loss": total_reg_loss / max(n_samples, 1),
        "cls_loss": total_cls_loss / max(n_samples, 1),
        "gate_reg": total_gate_reg / max(n_samples, 1),
    }


def make_splits(index: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_col = index["split"].astype(str).str.lower()

    train_idx = np.where(split_col == "train")[0]
    dev_idx = np.where(split_col.isin(["dev", "val", "valid", "validation"]))[0]
    test_idx = np.where(split_col == "test")[0]

    if len(train_idx) == 0 or len(dev_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            "Invalid split counts. Expected split values train/dev/test.\n"
            f"Counts:\n{split_col.value_counts()}"
        )

    return train_idx, dev_idx, test_idx


def build_run_name(args: argparse.Namespace) -> str:
    if args.run_name:
        return args.run_name

    md = "mdrop" if args.modality_dropout else "nomdrop"
    gr = f"gate{args.gate_reg_beta:g}" if args.gate_reg_beta > 0 else "nogate"
    task_tag = "cls_only" if args.task == "cls_only" else "multi"

    return (
        f"{task_tag}"
        f"_fusion_{args.fusion}"
        f"_aux{args.aux_scale:g}"
        f"_wd{args.weight_decay:g}"
        f"_{md}_{gr}"
        f"_seed{args.seed}"
    )


def save_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run(args: argparse.Namespace, soft_targets=None) -> Dict[str, float]:
    set_seed(args.seed)

    features_dir = Path(args.features_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    run_name = build_run_name(args)
    run_dir = output_dir / run_name

    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Run name: {run_name}")
    print(f"Task:     {args.task}")
    print(f"Features: {features_dir}")
    print(f"Output:   {run_dir}")
    print("=" * 80)

    save_json(run_dir / "args.json", vars(args))

    raw_bundle = load_features(features_dir)

    train_idx, dev_idx, test_idx = make_splits(raw_bundle.index)

    print("Feature shapes:")
    print(f"  text   : {raw_bundle.text.shape}")
    print(f"  audio  : {raw_bundle.audio.shape}")
    print(f"  visual : {raw_bundle.visual.shape}")

    print("Split counts:")
    print(
        f"  train: {len(train_idx)} segments, "
        f"{raw_bundle.index.iloc[train_idx]['participant_id'].nunique()} participants"
    )
    print(
        f"  dev  : {len(dev_idx)} segments, "
        f"{raw_bundle.index.iloc[dev_idx]['participant_id'].nunique()} participants"
    )
    print(
        f"  test : {len(test_idx)} segments, "
        f"{raw_bundle.index.iloc[test_idx]['participant_id'].nunique()} participants"
    )

    train_mask = np.zeros(len(raw_bundle.index), dtype=bool)
    train_mask[train_idx] = True

    normalizer = fit_normalizer(raw_bundle, train_mask)
    bundle = apply_normalizer(raw_bundle, normalizer)

    train_ds = TriModalDataset(bundle, train_idx)
    dev_ds = TriModalDataset(bundle, dev_idx)
    test_ds = TriModalDataset(bundle, test_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    if soft_targets is not None:
        from .distillation import SoftBatches

        train_loader = SoftBatches(
            train_loader, raw_bundle.index.participant_id.to_numpy(), soft_targets
        )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print(f"Device: {device}")

    model = TCAGFusionV2(
        text_dim=bundle.text.shape[1],
        audio_dim=bundle.audio.shape[1],
        visual_dim=bundle.visual.shape[1],
        hidden_dim=args.hidden_dim,
        fusion=args.fusion,
        aux_scale=args.aux_scale,
        text_dropout=args.text_dropout,
        audio_dropout=args.audio_dropout,
        visual_dropout=args.visual_dropout,
        fusion_dropout=args.fusion_dropout,
        modality_dropout=args.modality_dropout,
        audio_drop_prob=args.audio_drop_prob,
        visual_drop_prob=args.visual_drop_prob,
    ).to(device)

    optimizer = build_optimizer(
        model=model,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if args.reg_loss == "mse":
        reg_criterion = nn.MSELoss()
    elif args.reg_loss == "huber":
        reg_criterion = nn.SmoothL1Loss(beta=args.huber_beta)
    else:
        raise ValueError(f"Unknown reg_loss: {args.reg_loss}")

    if args.use_pos_weight:
        y_train_cls = bundle.y_cls[train_idx]
        n_pos = float((y_train_cls == 1).sum())
        n_neg = float((y_train_cls == 0).sum())

        pos_weight_value = n_neg / max(n_pos, 1.0)
        pos_weight = torch.tensor(
            [pos_weight_value], dtype=torch.float32, device=device
        )

        print(f"Using BCE pos_weight={pos_weight_value:.4f}")

        cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        cls_criterion = nn.BCEWithLogitsLoss()

    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    history = []

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            reg_criterion=reg_criterion,
            cls_criterion=cls_criterion,
            device=device,
            alpha_cls=args.alpha_cls,
            gate_reg_beta=args.gate_reg_beta,
            grad_clip=args.grad_clip,
            task=args.task,
        )

        dev_pred = predict(model, dev_loader, bundle, device)
        dev_metrics = evaluate_prediction_df(dev_pred, threshold=args.threshold)

        current_score = metric_for_monitor(dev_metrics, args.monitor, task=args.task)

        row = {
            "epoch": epoch,
            "task": args.task,
            "train_loss": train_stats["loss"],
            "train_reg_loss": train_stats["reg_loss"],
            "train_cls_loss": train_stats["cls_loss"],
            "train_gate_reg": train_stats["gate_reg"],
            "monitor_score": current_score,
        }

        for level in ["segment", "participant"]:
            for k, v in dev_metrics[level].items():
                if k in ["TP", "TN", "FP", "FN"]:
                    continue
                row[f"dev_{level}_{k}"] = v

        history.append(row)

        is_better = current_score > best_score + args.min_delta

        if is_better:
            best_score = current_score
            best_epoch = epoch

            best_state = {
                "model": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
                "epoch": epoch,
                "score": best_score,
            }

            bad_epochs = 0

        else:
            bad_epochs += 1

        if epoch == 1 or epoch % args.print_every == 0 or is_better:
            tag = "*" if is_better else " "

            print(
                f"{tag} Epoch {epoch:03d} | "
                f"loss={train_stats['loss']:.4f} "
                f"reg={train_stats['reg_loss']:.4f} "
                f"cls={train_stats['cls_loss']:.4f} "
                f"gate={train_stats['gate_reg']:.4f} | "
                f"dev_part RMSE={dev_metrics['participant']['RMSE']:.4f} "
                f"MAE={dev_metrics['participant']['MAE']:.4f} "
                f"ACC={dev_metrics['participant']['ACC']:.4f} "
                f"F1={dev_metrics['participant']['F1']:.4f} | "
                f"score={current_score:.4f}"
            )

        if bad_epochs >= args.patience:
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best epoch = {best_epoch}, best score = {best_score:.4f}"
            )
            break

    elapsed = time.time() - start_time

    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dir / "history.csv", index=False, encoding="utf-8-sig")

    if best_state is None:
        raise RuntimeError("Training failed: no best state was recorded.")

    model.load_state_dict(best_state["model"])

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "best_epoch": best_epoch,
            "best_score": best_score,
        },
        run_dir / "best_model.pt",
    )

    dev_pred = predict(model, dev_loader, bundle, device)
    test_pred = predict(model, test_loader, bundle, device)

    dev_pred.to_csv(run_dir / "dev_predictions.csv", index=False, encoding="utf-8-sig")
    test_pred.to_csv(
        run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    dev_part = participant_aggregate(dev_pred)
    test_part = participant_aggregate(test_pred)

    dev_part.to_csv(
        run_dir / "dev_participant_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    test_part.to_csv(
        run_dir / "test_participant_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    dev_metrics = evaluate_prediction_df(dev_pred, threshold=args.threshold)
    test_metrics = evaluate_prediction_df(test_pred, threshold=args.threshold)

    metrics_out = {
        "run_name": run_name,
        "task": args.task,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "elapsed_seconds": elapsed,
        "dev": dev_metrics,
        "test": test_metrics,
    }

    save_json(run_dir / "metrics.json", metrics_out)

    print("\n" + "=" * 80)
    print(f"Finished: {run_name}")
    print(f"Task: {args.task}")
    print(f"Best epoch: {best_epoch}")
    print(format_metrics("DEV  segment    ", dev_metrics["segment"]))
    print(format_metrics("DEV  participant", dev_metrics["participant"]))
    print(format_metrics("TEST segment    ", test_metrics["segment"]))
    print(format_metrics("TEST participant", test_metrics["participant"]))
    print("=" * 80)

    summary_row = {
        "run_name": run_name,
        "task": args.task,
        "seed": args.seed,
        "fusion": args.fusion,
        "aux_scale": args.aux_scale,
        "weight_decay": args.weight_decay,
        "text_dropout": args.text_dropout,
        "audio_dropout": args.audio_dropout,
        "visual_dropout": args.visual_dropout,
        "fusion_dropout": args.fusion_dropout,
        "modality_dropout": args.modality_dropout,
        "audio_drop_prob": args.audio_drop_prob,
        "visual_drop_prob": args.visual_drop_prob,
        "gate_reg_beta": args.gate_reg_beta,
        "monitor": args.monitor,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "elapsed_seconds": elapsed,
    }

    for split_name, metrics_pack in [
        ("dev", dev_metrics),
        ("test", test_metrics),
    ]:
        for level in ["segment", "participant"]:
            for k, v in metrics_pack[level].items():
                summary_row[f"{split_name}_{level}_{k}"] = v

    summary_path = output_dir / "summary_step1_regularization.csv"
    summary_df = pd.DataFrame([summary_row])

    if summary_path.exists():
        old = pd.read_csv(summary_path)
        summary_df = pd.concat([old, summary_df], ignore_index=True)

    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return summary_row


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TCAG-Net v2 fusion training with regularization."
    )

    parser.add_argument("--features_dir", type=str, default="features")
    parser.add_argument(
        "--output_dir", type=str, default="results_v2/step1_regularization"
    )
    parser.add_argument("--run_name", type=str, default="")

    parser.add_argument(
        "--task",
        type=str,
        default="multi",
        choices=["multi", "cls_only"],
        help="multi: regression + classification; cls_only: classification only",
    )

    parser.add_argument(
        "--fusion",
        type=str,
        default="text_gating",
        choices=["text_only", "concat", "average", "gating", "text_gating"],
    )

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--aux_scale", type=float, default=0.02)

    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Optional shared dropout override.",
    )

    parser.add_argument("--text_dropout", type=float, default=0.2)
    parser.add_argument("--audio_dropout", type=float, default=0.3)
    parser.add_argument("--visual_dropout", type=float, default=0.4)
    parser.add_argument("--fusion_dropout", type=float, default=0.3)

    parser.add_argument("--modality_dropout", action="store_true")
    parser.add_argument("--audio_drop_prob", type=float, default=0.1)
    parser.add_argument("--visual_drop_prob", type=float, default=0.2)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=256)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--alpha_cls", type=float, default=1.0)

    parser.add_argument(
        "--reg_loss",
        type=str,
        default="mse",
        choices=["mse", "huber"],
    )

    parser.add_argument("--huber_beta", type=float, default=1.0)

    parser.add_argument("--gate_reg_beta", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--use_pos_weight", action="store_true")

    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min_delta", type=float, default=1e-6)

    parser.add_argument(
        "--monitor",
        type=str,
        default="participant_f1",
        choices=[
            "participant_f1",
            "participant_rmse",
            "participant_mae",
            "hybrid",
        ],
    )

    parser.add_argument("--threshold", type=float, default=0.5)

    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--print_every", type=int, default=5)

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.dropout is not None:
        args.text_dropout = args.dropout
        args.audio_dropout = args.dropout
        args.visual_dropout = args.dropout
        args.fusion_dropout = args.dropout

    run(args)


if __name__ == "__main__":
    main()
