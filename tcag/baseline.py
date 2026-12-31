import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .data import validate


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BaselineDataset(Dataset):
    def __init__(self, x, y_reg, y_cls, participant_ids):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y_reg = torch.tensor(y_reg, dtype=torch.float32)
        self.y_cls = torch.tensor(y_cls, dtype=torch.long)
        self.participant_ids = np.asarray(participant_ids)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return {
            "x": self.x[idx],
            "y_reg": self.y_reg[idx],
            "y_cls": self.y_cls[idx],
            "participant_id": int(self.participant_ids[idx]),
        }


class BaselineModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.3):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.regressor = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        h = self.encoder(x)

        reg = self.regressor(h).squeeze(-1)
        cls = self.classifier(h)

        return reg, cls


def load_all_features(features):
    index_path = os.path.join(features, "feature_index.csv")

    text_path = os.path.join(features, "text_features.npy")
    audio_path = os.path.join(features, "audio_features.npy")
    visual_path = os.path.join(features, "visual_features.npy")

    label_reg_path = os.path.join(features, "labels_reg.npy")
    label_cls_path = os.path.join(features, "labels_cls.npy")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"feature_index.csv not found: {index_path}")

    index = pd.read_csv(index_path)

    text = np.load(text_path)
    audio = np.load(audio_path)
    visual = np.load(visual_path)

    y_reg = np.load(label_reg_path)
    y_cls = np.load(label_cls_path)

    n = len(index)

    if not (len(text) == len(audio) == len(visual) == len(y_reg) == len(y_cls) == n):
        raise ValueError(
            f"Length mismatch: index={n}, text={len(text)}, audio={len(audio)}, "
            f"visual={len(visual)}, y_reg={len(y_reg)}, y_cls={len(y_cls)}"
        )

    return index, text, audio, visual, y_reg, y_cls


def select_modality_features(modality, text, audio, visual):
    if modality == "text":
        return text

    if modality == "audio":
        return audio

    if modality == "visual":
        return visual

    if modality == "concat":
        return np.concatenate([text, audio, visual], axis=1)

    raise ValueError(f"Unknown modality: {modality}")


def standardize_by_train(index, x, y_reg):
    train_mask = index["split"].values == "train"
    dev_mask = index["split"].values == "dev"
    test_mask = index["split"].values == "test"

    x_scaler = StandardScaler()

    x_train = x_scaler.fit_transform(x[train_mask])
    x_dev = x_scaler.transform(x[dev_mask])
    x_test = x_scaler.transform(x[test_mask])

    y_mean = y_reg[train_mask].mean()
    y_std = y_reg[train_mask].std()

    if y_std < 1e-6:
        y_std = 1.0

    y_reg_train = (y_reg[train_mask] - y_mean) / y_std
    y_reg_dev = (y_reg[dev_mask] - y_mean) / y_std
    y_reg_test = (y_reg[test_mask] - y_mean) / y_std

    masks = {
        "train": train_mask,
        "dev": dev_mask,
        "test": test_mask,
    }

    features = {
        "train": (x_train, y_reg_train),
        "dev": (x_dev, y_reg_dev),
        "test": (x_test, y_reg_test),
    }

    label_info = {
        "y_mean": float(y_mean),
        "y_std": float(y_std),
    }

    return masks, features, label_info


def build_loaders(index, x, y_reg, y_cls, batch_size):
    masks, features, label_info = standardize_by_train(
        index=index,
        x=x,
        y_reg=y_reg,
    )

    datasets = {}

    for split in ["train", "dev", "test"]:
        mask = masks[split]
        x_split, y_reg_split = features[split]

        datasets[split] = BaselineDataset(
            x=x_split,
            y_reg=y_reg_split,
            y_cls=y_cls[mask],
            participant_ids=index.loc[mask, "participant_id"].values,
        )

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        ),
        "dev": DataLoader(
            datasets["dev"],
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        ),
    }

    label_info["train_cls"] = y_cls[masks["train"]]

    return loaders, label_info


def get_class_weights(y_cls_train, device):
    counts = np.bincount(y_cls_train.astype(int), minlength=2)
    total = counts.sum()

    weights = total / (2.0 * np.maximum(counts, 1))
    weights = torch.tensor(weights, dtype=torch.float32).to(device)

    return weights


def evaluate(model, loader, device, y_mean, y_std):
    model.eval()

    all_pid = []
    all_reg_pred = []
    all_reg_true = []
    all_cls_prob = []
    all_cls_true = []

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y_reg = batch["y_reg"].to(device)
            y_cls = batch["y_cls"].to(device)

            reg_pred_norm, cls_logits = model(x)

            cls_prob = torch.softmax(cls_logits, dim=-1)[:, 1]

            reg_pred = reg_pred_norm.cpu().numpy() * y_std + y_mean
            reg_true = y_reg.cpu().numpy() * y_std + y_mean

            all_pid.extend(batch["participant_id"].cpu().numpy().tolist())
            all_reg_pred.extend(reg_pred.tolist())
            all_reg_true.extend(reg_true.tolist())
            all_cls_prob.extend(cls_prob.cpu().numpy().tolist())
            all_cls_true.extend(y_cls.cpu().numpy().tolist())

    df = pd.DataFrame(
        {
            "participant_id": all_pid,
            "reg_pred": all_reg_pred,
            "reg_true": all_reg_true,
            "cls_prob": all_cls_prob,
            "cls_true": all_cls_true,
        }
    )

    seg_rmse = mean_squared_error(df["reg_true"], df["reg_pred"]) ** 0.5
    seg_mae = mean_absolute_error(df["reg_true"], df["reg_pred"])

    seg_pred_cls = (df["cls_prob"] >= 0.5).astype(int)

    seg_acc = accuracy_score(df["cls_true"], seg_pred_cls)
    seg_f1 = f1_score(df["cls_true"], seg_pred_cls, zero_division=0)
    seg_precision = precision_score(df["cls_true"], seg_pred_cls, zero_division=0)
    seg_recall = recall_score(df["cls_true"], seg_pred_cls, zero_division=0)

    agg = (
        df.groupby("participant_id")
        .agg(
            {
                "reg_pred": "mean",
                "reg_true": "first",
                "cls_prob": "mean",
                "cls_true": "first",
            }
        )
        .reset_index()
    )

    part_rmse = mean_squared_error(agg["reg_true"], agg["reg_pred"]) ** 0.5
    part_mae = mean_absolute_error(agg["reg_true"], agg["reg_pred"])

    part_pred_cls = (agg["cls_prob"] >= 0.5).astype(int)

    part_acc = accuracy_score(agg["cls_true"], part_pred_cls)
    part_f1 = f1_score(agg["cls_true"], part_pred_cls, zero_division=0)
    part_precision = precision_score(agg["cls_true"], part_pred_cls, zero_division=0)
    part_recall = recall_score(agg["cls_true"], part_pred_cls, zero_division=0)

    metrics = {
        "seg_rmse": seg_rmse,
        "seg_mae": seg_mae,
        "seg_acc": seg_acc,
        "seg_f1": seg_f1,
        "seg_precision": seg_precision,
        "seg_recall": seg_recall,
        "part_rmse": part_rmse,
        "part_mae": part_mae,
        "part_acc": part_acc,
        "part_f1": part_f1,
        "part_precision": part_precision,
        "part_recall": part_recall,
    }

    return metrics, df


def print_metrics(name, metrics):
    print(f"\n[{name}]")

    print(
        f"Segment-level      | "
        f"RMSE={metrics['seg_rmse']:.4f} "
        f"MAE={metrics['seg_mae']:.4f} "
        f"ACC={metrics['seg_acc']:.4f} "
        f"F1={metrics['seg_f1']:.4f} "
        f"P={metrics['seg_precision']:.4f} "
        f"R={metrics['seg_recall']:.4f}"
    )

    print(
        f"Participant-level  | "
        f"RMSE={metrics['part_rmse']:.4f} "
        f"MAE={metrics['part_mae']:.4f} "
        f"ACC={metrics['part_acc']:.4f} "
        f"F1={metrics['part_f1']:.4f} "
        f"P={metrics['part_precision']:.4f} "
        f"R={metrics['part_recall']:.4f}"
    )


def train(args):
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("[INFO] TCAG-Net baseline training")
    print(f"[INFO] Modality    : {args.modality}")
    print(f"[INFO] Device      : {device}")
    print(f"[INFO] Seed        : {args.seed}")
    print(f"[INFO] Hidden dim  : {args.hidden_dim}")
    print(f"[INFO] Dropout     : {args.dropout}")
    print(f"[INFO] LR          : {args.lr}")
    print("=" * 80)

    index, text, audio, visual, y_reg, y_cls = load_all_features(args.features)

    x = select_modality_features(
        modality=args.modality,
        text=text,
        audio=audio,
        visual=visual,
    )

    print(f"[INFO] Feature shape: {x.shape}")
    print(f"[INFO] PHQ range    : min={y_reg.min()}, max={y_reg.max()}")
    print(f"[INFO] Class count  : {np.bincount(y_cls.astype(int), minlength=2)}")

    loaders, label_info = build_loaders(
        index=index,
        x=x,
        y_reg=y_reg,
        y_cls=y_cls,
        batch_size=args.batch_size,
    )

    model = BaselineModel(
        input_dim=x.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    reg_loss_fn = nn.MSELoss()

    cls_weights = get_class_weights(label_info["train_cls"], device)
    cls_loss_fn = nn.CrossEntropyLoss(weight=cls_weights)

    best_dev_rmse = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_reg_loss = 0.0
        total_cls_loss = 0.0

        for batch in loaders["train"]:
            x_batch = batch["x"].to(device)
            y_reg_batch = batch["y_reg"].to(device)
            y_cls_batch = batch["y_cls"].to(device)

            reg_pred, cls_logits = model(x_batch)

            reg_loss = reg_loss_fn(reg_pred, y_reg_batch)
            cls_loss = cls_loss_fn(cls_logits, y_cls_batch)

            loss = reg_loss + args.alpha_cls * cls_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = len(x_batch)

            total_loss += loss.item() * bs
            total_reg_loss += reg_loss.item() * bs
            total_cls_loss += cls_loss.item() * bs

        avg_loss = total_loss / len(loaders["train"].dataset)
        avg_reg_loss = total_reg_loss / len(loaders["train"].dataset)
        avg_cls_loss = total_cls_loss / len(loaders["train"].dataset)

        dev_metrics, _ = evaluate(
            model=model,
            loader=loaders["dev"],
            device=device,
            y_mean=label_info["y_mean"],
            y_std=label_info["y_std"],
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Loss={avg_loss:.4f} "
            f"Reg={avg_reg_loss:.4f} "
            f"Cls={avg_cls_loss:.4f} | "
            f"Dev Part RMSE={dev_metrics['part_rmse']:.4f} "
            f"MAE={dev_metrics['part_mae']:.4f} "
            f"F1={dev_metrics['part_f1']:.4f}"
        )

        if dev_metrics["part_rmse"] < best_dev_rmse:
            best_dev_rmse = dev_metrics["part_rmse"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"[INFO] Early stopping at epoch {epoch}")
            print(
                f"[INFO] Best epoch: {best_epoch}, "
                f"Best Dev Part RMSE: {best_dev_rmse:.4f}"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    dev_metrics, dev_pred = evaluate(
        model=model,
        loader=loaders["dev"],
        device=device,
        y_mean=label_info["y_mean"],
        y_std=label_info["y_std"],
    )

    test_metrics, test_pred = evaluate(
        model=model,
        loader=loaders["test"],
        device=device,
        y_mean=label_info["y_mean"],
        y_std=label_info["y_std"],
    )

    print_metrics("Best Dev", dev_metrics)
    print_metrics("Test", test_metrics)

    result_row = {
        "modality": args.modality,
        "seed": args.seed,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "alpha_cls": args.alpha_cls,
        "best_epoch": best_epoch,
        **{f"dev_{k}": v for k, v in dev_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }

    result_path = os.path.join(
        args.output, f"baseline_{args.modality}_seed{args.seed}.csv"
    )

    pd.DataFrame([result_row]).to_csv(
        result_path,
        index=False,
        encoding="utf-8-sig",
    )

    dev_pred_path = os.path.join(
        args.output, f"baseline_{args.modality}_dev_predictions_seed{args.seed}.csv"
    )

    test_pred_path = os.path.join(
        args.output, f"baseline_{args.modality}_test_predictions_seed{args.seed}.csv"
    )

    dev_pred.to_csv(dev_pred_path, index=False, encoding="utf-8-sig")
    test_pred.to_csv(test_pred_path, index=False, encoding="utf-8-sig")

    print(f"\n[INFO] Result saved to: {result_path}")
    print(f"[INFO] Dev predictions saved to: {dev_pred_path}")
    print(f"[INFO] Test predictions saved to: {test_pred_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modality",
        type=str,
        default="text",
        choices=["text", "audio", "visual", "concat"],
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--alpha_cls", type=float, default=0.5)

    parser.add_argument("--patience", type=int, default=12)

    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate(args.features)
    args.output.mkdir(parents=True, exist_ok=False)
    train(args)


if __name__ == "__main__":
    main()
