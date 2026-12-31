import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_div(a, b):
    return float(a / b) if b != 0 else 0.0


def binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc = safe_div(tp + tn, len(y_true))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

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


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(float)
    y_pred = np.asarray(y_pred).astype(float)

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    return {
        "RMSE": rmse,
        "MAE": mae,
    }


def combined_metrics(y_reg, reg_pred, y_cls, cls_prob, threshold=0.5):
    out = {}
    out.update(regression_metrics(y_reg, reg_pred))
    out.update(binary_metrics(y_cls, cls_prob, threshold))
    return out


def format_metrics(prefix, m):
    return (
        f"{prefix} "
        f"RMSE={m['RMSE']:.4f} "
        f"MAE={m['MAE']:.4f} "
        f"ACC={m['ACC']:.4f} "
        f"F1={m['F1']:.4f} "
        f"P={m['Precision']:.4f} "
        f"R={m['Recall']:.4f}"
    )


def monitor_score(metrics, monitor):
    if monitor == "participant_f1":
        return metrics["F1"]

    if monitor == "participant_rmse":
        return -metrics["RMSE"]

    if monitor == "participant_mae":
        return -metrics["MAE"]

    if monitor == "hybrid":
        return metrics["F1"] + 0.25 * metrics["ACC"] - 0.03 * metrics["RMSE"]

    raise ValueError(f"Unknown monitor: {monitor}")


class FeatureStore:
    def __init__(self, features_dir: str):
        features_dir = Path(features_dir)

        self.text = np.load(features_dir / "text_features.npy").astype(np.float32)
        self.audio = np.load(features_dir / "audio_features.npy").astype(np.float32)
        self.visual = np.load(features_dir / "visual_features.npy").astype(np.float32)
        self.y_reg = np.load(features_dir / "labels_reg.npy").astype(np.float32)
        self.y_cls = np.load(features_dir / "labels_cls.npy").astype(np.float32)
        self.index = pd.read_csv(features_dir / "feature_index.csv")

        required = ["participant_id", "segment_id", "split"]
        for col in required:
            if col not in self.index.columns:
                raise ValueError(f"feature_index.csv missing column: {col}")

        n = len(self.index)
        for name, arr in [
            ("text", self.text),
            ("audio", self.audio),
            ("visual", self.visual),
            ("labels_reg", self.y_reg),
            ("labels_cls", self.y_cls),
        ]:
            if len(arr) != n:
                raise ValueError(f"{name} length mismatch: {len(arr)} vs {n}")

        self.text = np.nan_to_num(self.text, nan=0.0, posinf=0.0, neginf=0.0)
        self.audio = np.nan_to_num(self.audio, nan=0.0, posinf=0.0, neginf=0.0)
        self.visual = np.nan_to_num(self.visual, nan=0.0, posinf=0.0, neginf=0.0)

    def normalize_train_only(self):
        split = self.index["split"].astype(str).str.lower()
        train_mask = (split == "train").values

        def norm(x):
            mean = x[train_mask].mean(axis=0, keepdims=True).astype(np.float32)
            std = x[train_mask].std(axis=0, keepdims=True).astype(np.float32)
            std[std < 1e-6] = 1.0
            return np.nan_to_num(
                (x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32)

        self.text = norm(self.text)
        self.audio = norm(self.audio)
        self.visual = norm(self.visual)


class ParticipantDataset(Dataset):
    def __init__(self, store: FeatureStore, split_name: str):
        self.store = store

        split = store.index["split"].astype(str).str.lower()

        if split_name == "train":
            mask = split == "train"
        elif split_name == "dev":
            mask = split.isin(["dev", "val", "valid", "validation"])
        elif split_name == "test":
            mask = split == "test"
        else:
            raise ValueError(f"Unknown split: {split_name}")

        df = store.index[mask].copy()
        self.participants = []

        for pid, g in df.groupby("participant_id"):
            row_indices = g.index.values.astype(np.int64)

            y_reg = float(store.y_reg[row_indices[0]])
            y_cls = float(store.y_cls[row_indices[0]])

            self.participants.append(
                {
                    "participant_id": pid,
                    "row_indices": row_indices,
                    "y_reg": y_reg,
                    "y_cls": y_cls,
                }
            )

        self.participants = sorted(self.participants, key=lambda x: x["participant_id"])

    def __len__(self):
        return len(self.participants)

    def __getitem__(self, idx):
        item = self.participants[idx]
        rows = item["row_indices"]

        return {
            "participant_id": item["participant_id"],
            "text": torch.from_numpy(self.store.text[rows]),
            "audio": torch.from_numpy(self.store.audio[rows]),
            "visual": torch.from_numpy(self.store.visual[rows]),
            "mask": torch.ones(len(rows), dtype=torch.float32),
            "y_reg": torch.tensor(item["y_reg"], dtype=torch.float32),
            "y_cls": torch.tensor(item["y_cls"], dtype=torch.float32),
        }


def collate_participants(batch):
    bsz = len(batch)
    max_len = max(x["text"].shape[0] for x in batch)

    text_dim = batch[0]["text"].shape[1]
    audio_dim = batch[0]["audio"].shape[1]
    visual_dim = batch[0]["visual"].shape[1]

    text = torch.zeros(bsz, max_len, text_dim, dtype=torch.float32)
    audio = torch.zeros(bsz, max_len, audio_dim, dtype=torch.float32)
    visual = torch.zeros(bsz, max_len, visual_dim, dtype=torch.float32)
    mask = torch.zeros(bsz, max_len, dtype=torch.float32)

    y_reg = torch.zeros(bsz, dtype=torch.float32)
    y_cls = torch.zeros(bsz, dtype=torch.float32)
    pids = []

    for i, item in enumerate(batch):
        n = item["text"].shape[0]

        text[i, :n] = item["text"]
        audio[i, :n] = item["audio"]
        visual[i, :n] = item["visual"]
        mask[i, :n] = 1.0

        y_reg[i] = item["y_reg"]
        y_cls[i] = item["y_cls"]
        pids.append(item["participant_id"])

    return {
        "participant_id": pids,
        "text": text,
        "audio": audio,
        "visual": visual,
        "mask": mask,
        "y_reg": y_reg,
        "y_cls": y_cls,
    }


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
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

    def forward(self, x):
        return self.net(x)


class TCAGMIL(nn.Module):
    def __init__(
        self,
        text_dim,
        audio_dim,
        visual_dim,
        hidden_dim=256,
        aux_scale=0.01,
        text_dropout=0.2,
        audio_dropout=0.3,
        visual_dropout=0.3,
        fusion_dropout=0.25,
        attention_dropout=0.2,
        fusion="text_gating",
    ):
        super().__init__()

        self.fusion = fusion
        self.aux_scale = float(aux_scale)

        self.text_encoder = ModalityEncoder(text_dim, hidden_dim, text_dropout)
        self.audio_encoder = ModalityEncoder(audio_dim, hidden_dim, audio_dropout)
        self.visual_encoder = ModalityEncoder(visual_dim, hidden_dim, visual_dropout)

        self.fusion_dropout = nn.Dropout(fusion_dropout)

        if fusion == "text_gating":
            self.aux_gate = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.ReLU(),
                nn.Dropout(fusion_dropout),
                nn.Linear(hidden_dim, 2),
            )
        elif fusion == "concat":
            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(fusion_dropout),
            )
        elif fusion == "average":
            pass
        elif fusion == "text_only":
            pass
        else:
            raise ValueError(f"Unknown fusion: {fusion}")

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Dropout(attention_dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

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

    def encode_segments(self, text, audio, visual):
        B, T, _ = text.shape

        text_f = self.text_encoder(text.reshape(B * T, -1)).reshape(B, T, -1)
        audio_f = self.audio_encoder(audio.reshape(B * T, -1)).reshape(B, T, -1)
        visual_f = self.visual_encoder(visual.reshape(B * T, -1)).reshape(B, T, -1)

        if self.fusion == "text_only":
            fused = text_f

        elif self.fusion == "average":
            fused = (text_f + audio_f + visual_f) / 3.0

        elif self.fusion == "concat":
            fused = self.fusion_proj(torch.cat([text_f, audio_f, visual_f], dim=-1))

        elif self.fusion == "text_gating":
            gate_logits = self.aux_gate(torch.cat([text_f, audio_f, visual_f], dim=-1))
            gates = torch.sigmoid(gate_logits)
            wa = gates[..., 0:1]
            wv = gates[..., 1:2]

            fused = text_f + self.aux_scale * (wa * audio_f + wv * visual_f)

        else:
            raise RuntimeError("Unsupported fusion")

        fused = self.fusion_dropout(fused)
        return fused

    def forward(self, text, audio, visual, mask):
        fused = self.encode_segments(text, audio, visual)

        att_logits = self.attention(fused).squeeze(-1)

        # Mask padded segments.
        att_logits = att_logits.masked_fill(mask <= 0, -1e9)

        att = torch.softmax(att_logits, dim=-1)

        # Safety for all-masked impossible case.
        att = att * mask
        att = att / torch.clamp(att.sum(dim=-1, keepdim=True), min=1e-6)

        participant_repr = torch.sum(fused * att.unsqueeze(-1), dim=1)

        reg_pred = self.reg_head(participant_repr).squeeze(-1)
        cls_logit = self.cls_head(participant_repr).squeeze(-1)

        return reg_pred, cls_logit, att


def build_optimizer(model, lr, weight_decay):
    decay_params = []
    no_decay_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        low = name.lower()

        if low.endswith("bias") or "norm" in low or "bn" in low or "layernorm" in low:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def train_one_epoch(
    model, loader, optimizer, reg_criterion, cls_criterion, device, alpha_cls, grad_clip
):
    model.train()

    total_loss = 0.0
    total_reg = 0.0
    total_cls = 0.0
    n = 0

    for batch in loader:
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        visual = batch["visual"].to(device)
        mask = batch["mask"].to(device)
        y_reg = batch["y_reg"].to(device)
        y_cls = batch["y_cls"].to(device)

        optimizer.zero_grad(set_to_none=True)

        reg_pred, cls_logit, _ = model(text, audio, visual, mask)

        reg_loss = reg_criterion(reg_pred, y_reg)
        cls_loss = cls_criterion(cls_logit, y_cls)

        loss = reg_loss + alpha_cls * cls_loss

        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        bs = len(y_reg)
        n += bs
        total_loss += float(loss.detach().cpu()) * bs
        total_reg += float(reg_loss.detach().cpu()) * bs
        total_cls += float(cls_loss.detach().cpu()) * bs

    return {
        "loss": total_loss / max(n, 1),
        "reg_loss": total_reg / max(n, 1),
        "cls_loss": total_cls / max(n, 1),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()

    rows = []

    for batch in loader:
        text = batch["text"].to(device)
        audio = batch["audio"].to(device)
        visual = batch["visual"].to(device)
        mask = batch["mask"].to(device)

        reg_pred, cls_logit, att = model(text, audio, visual, mask)
        cls_prob = torch.sigmoid(cls_logit)

        for i, pid in enumerate(batch["participant_id"]):
            rows.append(
                {
                    "participant_id": pid,
                    "y_reg": float(batch["y_reg"][i].cpu().numpy()),
                    "y_cls": float(batch["y_cls"][i].cpu().numpy()),
                    "reg_pred": float(reg_pred[i].detach().cpu().numpy()),
                    "cls_prob": float(cls_prob[i].detach().cpu().numpy()),
                    "n_segments": int(batch["mask"][i].sum().item()),
                    "max_attention": float(att[i].max().detach().cpu().numpy()),
                    "attention_entropy": float(
                        -(att[i] * torch.log(att[i] + 1e-8))
                        .sum()
                        .detach()
                        .cpu()
                        .numpy()
                    ),
                }
            )

    return pd.DataFrame(rows)


def evaluate_df(df, threshold):
    return combined_metrics(
        df["y_reg"].values,
        df["reg_pred"].values,
        df["y_cls"].values,
        df["cls_prob"].values,
        threshold,
    )


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run(args, model_class=TCAGMIL):
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    run_name = (
        args.run_name or f"mil_{args.fusion}_aux{args.aux_scale:g}_seed{args.seed}"
    )
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    save_json(run_dir / "args.json", vars(args))

    store = FeatureStore(args.features_dir)
    store.normalize_train_only()

    train_ds = ParticipantDataset(store, "train")
    dev_ds = ParticipantDataset(store, "dev")
    test_ds = ParticipantDataset(store, "test")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_participants,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_participants,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_participants,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print("=" * 80)
    print(f"Run: {run_name}")
    print(f"Device: {device}")
    print(
        f"text={store.text.shape}, audio={store.audio.shape}, visual={store.visual.shape}"
    )
    print(f"participants train/dev/test = {len(train_ds)}/{len(dev_ds)}/{len(test_ds)}")
    print("=" * 80)

    model = model_class(
        text_dim=store.text.shape[1],
        audio_dim=store.audio.shape[1],
        visual_dim=store.visual.shape[1],
        hidden_dim=args.hidden_dim,
        aux_scale=args.aux_scale,
        text_dropout=args.text_dropout,
        audio_dropout=args.audio_dropout,
        visual_dropout=args.visual_dropout,
        fusion_dropout=args.fusion_dropout,
        attention_dropout=args.attention_dropout,
        fusion=args.fusion,
    ).to(device)

    optimizer = build_optimizer(model, args.lr, args.weight_decay)

    if args.reg_loss == "mse":
        reg_criterion = nn.MSELoss()
    elif args.reg_loss == "huber":
        reg_criterion = nn.SmoothL1Loss(beta=args.huber_beta)
    else:
        raise ValueError(args.reg_loss)

    if args.use_pos_weight:
        train_y = np.array([x["y_cls"] for x in train_ds.participants])
        n_pos = float((train_y == 1).sum())
        n_neg = float((train_y == 0).sum())
        pos_weight_value = n_neg / max(n_pos, 1.0)
        pos_weight = torch.tensor(
            [pos_weight_value], dtype=torch.float32, device=device
        )
        print(f"Using participant-level pos_weight={pos_weight_value:.4f}")
        cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        cls_criterion = nn.BCEWithLogitsLoss()

    best_score = -1e9
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    history = []

    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            reg_criterion,
            cls_criterion,
            device,
            args.alpha_cls,
            args.grad_clip,
        )

        dev_pred = predict(model, dev_loader, device)
        dev_metrics = evaluate_df(dev_pred, args.threshold)
        score = monitor_score(dev_metrics, args.monitor)

        is_best = score > best_score + args.min_delta

        if is_best:
            best_score = score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            bad_epochs = 0
        else:
            bad_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_reg_loss": train_stats["reg_loss"],
            "train_cls_loss": train_stats["cls_loss"],
            "score": score,
        }

        for k, v in dev_metrics.items():
            row[f"dev_{k}"] = v

        history.append(row)

        if epoch == 1 or epoch % args.print_every == 0 or is_best:
            tag = "*" if is_best else " "
            print(
                f"{tag} Epoch {epoch:03d} | "
                f"loss={train_stats['loss']:.4f} "
                f"reg={train_stats['reg_loss']:.4f} "
                f"cls={train_stats['cls_loss']:.4f} | "
                f"DEV RMSE={dev_metrics['RMSE']:.4f} "
                f"MAE={dev_metrics['MAE']:.4f} "
                f"ACC={dev_metrics['ACC']:.4f} "
                f"F1={dev_metrics['F1']:.4f} "
                f"P={dev_metrics['Precision']:.4f} "
                f"R={dev_metrics['Recall']:.4f} "
                f"score={score:.4f}"
            )

        if bad_epochs >= args.patience:
            print(
                f"Early stopping at epoch {epoch}. Best epoch={best_epoch}, best score={best_score:.4f}"
            )
            break

    elapsed = time.time() - start

    pd.DataFrame(history).to_csv(
        run_dir / "history.csv", index=False, encoding="utf-8-sig"
    )

    if best_state is None:
        raise RuntimeError("No best model found.")

    model.load_state_dict(best_state)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "best_epoch": best_epoch,
            "best_score": best_score,
        },
        run_dir / "best_model.pt",
    )

    dev_pred = predict(model, dev_loader, device)
    test_pred = predict(model, test_loader, device)

    dev_pred.to_csv(
        run_dir / "dev_participant_predictions.csv", index=False, encoding="utf-8-sig"
    )
    test_pred.to_csv(
        run_dir / "test_participant_predictions.csv", index=False, encoding="utf-8-sig"
    )

    dev_metrics = evaluate_df(dev_pred, args.threshold)
    test_metrics = evaluate_df(test_pred, args.threshold)

    metrics_out = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "elapsed_seconds": elapsed,
        "dev": dev_metrics,
        "test": test_metrics,
    }

    save_json(run_dir / "metrics.json", metrics_out)

    print("\n" + "=" * 80)
    print(f"Finished: {run_name}")
    print(f"Best epoch: {best_epoch}")
    print(format_metrics("DEV ", dev_metrics))
    print(format_metrics("TEST", test_metrics))
    print("=" * 80)

    summary_row = {
        "run_name": run_name,
        "seed": args.seed,
        "fusion": args.fusion,
        "aux_scale": args.aux_scale,
        "alpha_cls": args.alpha_cls,
        "threshold": args.threshold,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "elapsed_seconds": elapsed,
    }

    for split_name, m in [("dev", dev_metrics), ("test", test_metrics)]:
        for k, v in m.items():
            summary_row[f"{split_name}_{k}"] = v

    summary_path = output_dir / "summary_mil_v2.csv"
    summary = pd.DataFrame([summary_row])

    if summary_path.exists():
        old = pd.read_csv(summary_path)
        summary = pd.concat([old, summary], ignore_index=True)

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")


def build_parser():
    parser = argparse.ArgumentParser(description="Participant-level MIL TCAG-Net-M v2")

    parser.add_argument("--features_dir", type=str, default="features")
    parser.add_argument("--output_dir", type=str, default="results_v2/mil_v2")
    parser.add_argument("--run_name", type=str, default="")

    parser.add_argument(
        "--fusion",
        type=str,
        default="text_gating",
        choices=["text_gating", "concat", "average", "text_only"],
    )
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--aux_scale", type=float, default=0.01)

    parser.add_argument("--text_dropout", type=float, default=0.2)
    parser.add_argument("--audio_dropout", type=float, default=0.3)
    parser.add_argument("--visual_dropout", type=float, default=0.3)
    parser.add_argument("--fusion_dropout", type=float, default=0.25)
    parser.add_argument("--attention_dropout", type=float, default=0.2)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min_delta", type=float, default=1e-6)

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0001)

    parser.add_argument("--alpha_cls", type=float, default=1.5)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--use_pos_weight", action="store_true")

    parser.add_argument("--reg_loss", type=str, default="mse", choices=["mse", "huber"])
    parser.add_argument("--huber_beta", type=float, default=1.0)

    parser.add_argument(
        "--monitor",
        type=str,
        default="hybrid",
        choices=["participant_f1", "participant_rmse", "participant_mae", "hybrid"],
    )
    parser.add_argument("--grad_clip", type=float, default=5.0)

    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--print_every", type=int, default=5)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
