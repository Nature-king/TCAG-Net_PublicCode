import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def safe_div(a, b):
    return float(a / b) if b != 0 else 0.0


def binary_metrics(y_true, y_prob, threshold=0.55):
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


def all_metrics(df, threshold=0.55):
    out = {}
    out.update(regression_metrics(df["y_reg"], df["reg_pred"]))
    out.update(binary_metrics(df["y_cls"], df["cls_prob"], threshold))
    return out


def fmt(m):
    return (
        f"RMSE={m['RMSE']:.4f} "
        f"MAE={m['MAE']:.4f} "
        f"ACC={m['ACC']:.4f} "
        f"F1={m['F1']:.4f} "
        f"P={m['Precision']:.4f} "
        f"R={m['Recall']:.4f}"
    )


def load_pred(run_dir, split_name):
    path = Path(run_dir) / f"{split_name}_participant_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    df = pd.read_csv(path)

    required = ["participant_id", "y_reg", "y_cls", "reg_pred", "cls_prob"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"{path} missing column: {col}")

    return df[required].copy()


def merge_pair(tcag_df, milr_df):
    tcag = tcag_df.rename(
        columns={
            "reg_pred": "reg_tcag",
            "cls_prob": "cls_tcag",
        }
    )

    milr = milr_df.rename(
        columns={
            "reg_pred": "reg_milr",
            "cls_prob": "cls_milr",
        }
    )

    merged = tcag.merge(
        milr[["participant_id", "reg_milr", "cls_milr"]],
        on="participant_id",
        how="inner",
    )

    if len(merged) != len(tcag_df):
        raise ValueError(
            f"Merge row mismatch: tcag={len(tcag_df)}, merged={len(merged)}"
        )

    return merged


def apply_ensemble(merged, w_reg, cls_mode="tcag", w_cls=1.0):
    out = pd.DataFrame()
    out["participant_id"] = merged["participant_id"]
    out["y_reg"] = merged["y_reg"]
    out["y_cls"] = merged["y_cls"]

    out["reg_pred"] = w_reg * merged["reg_tcag"] + (1.0 - w_reg) * merged["reg_milr"]

    if cls_mode == "tcag":
        out["cls_prob"] = merged["cls_tcag"]
    elif cls_mode == "milr":
        out["cls_prob"] = merged["cls_milr"]
    elif cls_mode == "weighted":
        out["cls_prob"] = (
            w_cls * merged["cls_tcag"] + (1.0 - w_cls) * merged["cls_milr"]
        )
    else:
        raise ValueError(cls_mode)

    out["reg_tcag"] = merged["reg_tcag"]
    out["reg_milr"] = merged["reg_milr"]
    out["cls_tcag"] = merged["cls_tcag"]
    out["cls_milr"] = merged["cls_milr"]
    out["w_reg"] = w_reg
    out["cls_mode"] = cls_mode
    out["w_cls"] = w_cls

    return out


def tune_w_reg(dev_merged, threshold=0.55, mode="rmse"):
    best = None

    for w in np.arange(0.0, 1.0001, 0.01):
        pred = apply_ensemble(dev_merged, w_reg=float(w), cls_mode="tcag")
        m = all_metrics(pred, threshold=threshold)

        if mode == "rmse":
            score = -m["RMSE"]
        elif mode == "mae":
            score = -m["MAE"]
        elif mode == "hybrid":
            score = m["F1"] + 0.25 * m["ACC"] - 0.03 * m["RMSE"]
        else:
            raise ValueError(mode)

        if best is None or score > best["score"]:
            best = {
                "w_reg": float(w),
                "score": float(score),
                "metrics": m,
            }

    return best


def average_predictions(dfs):
    all_df = pd.concat(dfs, ignore_index=True)

    avg = all_df.groupby("participant_id", as_index=False).agg(
        y_reg=("y_reg", "first"),
        y_cls=("y_cls", "first"),
        reg_pred=("reg_pred", "mean"),
        cls_prob=("cls_prob", "mean"),
    )

    return avg


def add_metrics_to_row(row, prefix, metrics):
    for k, v in metrics.items():
        row[f"{prefix}_{k}"] = v


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="TCAG-Net-M v2 + MIL-R decision ensemble"
    )

    parser.add_argument(
        "--tcag_base", type=str, default="results_v2/step1_regularization"
    )
    parser.add_argument("--milr_base", type=str, default="results_v2/mil_v2")

    parser.add_argument(
        "--tcag_runs",
        type=str,
        default="audioslim_visualdyn_tcag_seed42,audioslim_visualdyn_tcag_seed123,audioslim_visualdyn_tcag_seed2024",
    )

    parser.add_argument(
        "--milr_runs",
        type=str,
        default="mil_rmse_alpha10_seed42,mil_rmse_alpha10_seed123,mil_rmse_alpha10_seed2024",
    )

    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument(
        "--tune_mode", type=str, default="rmse", choices=["rmse", "mae", "hybrid"]
    )
    parser.add_argument(
        "--output_dir", type=str, default="results_v2/ensemble_tcag_milr_v2"
    )

    args = parser.parse_args(argv)

    tcag_base = Path(args.tcag_base)
    milr_base = Path(args.milr_base)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tcag_runs = [x.strip() for x in args.tcag_runs.split(",") if x.strip()]
    milr_runs = [x.strip() for x in args.milr_runs.split(",") if x.strip()]

    if len(tcag_runs) != len(milr_runs):
        raise ValueError("tcag_runs and milr_runs must have the same length.")

    print("=" * 80)
    print("TCAG-Net-M v2 + MIL-R decision-level ensemble")
    print(f"Threshold : {args.threshold}")
    print(f"Tune mode : {args.tune_mode}")
    print("=" * 80)

    summary_rows = []

    tcag_dev_preds = []
    tcag_test_preds = []
    milr_dev_preds = []
    milr_test_preds = []

    ens_dev_preds = []
    ens_test_preds = []

    for tcag_run, milr_run in zip(tcag_runs, milr_runs):
        print("\n" + "-" * 80)
        print(f"TCAG: {tcag_run}")
        print(f"MILR: {milr_run}")

        tcag_dev = load_pred(tcag_base / tcag_run, "dev")
        tcag_test = load_pred(tcag_base / tcag_run, "test")

        milr_dev = load_pred(milr_base / milr_run, "dev")
        milr_test = load_pred(milr_base / milr_run, "test")

        tcag_dev_preds.append(tcag_dev)
        tcag_test_preds.append(tcag_test)
        milr_dev_preds.append(milr_dev)
        milr_test_preds.append(milr_test)

        dev_merged = merge_pair(tcag_dev, milr_dev)
        test_merged = merge_pair(tcag_test, milr_test)

        tcag_dev_m = all_metrics(tcag_dev, threshold=args.threshold)
        tcag_test_m = all_metrics(tcag_test, threshold=args.threshold)

        milr_dev_m = all_metrics(milr_dev, threshold=args.threshold)
        milr_test_m = all_metrics(milr_test, threshold=args.threshold)

        best = tune_w_reg(dev_merged, threshold=args.threshold, mode=args.tune_mode)
        w_reg = best["w_reg"]

        dev_ens = apply_ensemble(dev_merged, w_reg=w_reg, cls_mode="tcag")
        test_ens = apply_ensemble(test_merged, w_reg=w_reg, cls_mode="tcag")

        dev_ens_m = all_metrics(dev_ens, threshold=args.threshold)
        test_ens_m = all_metrics(test_ens, threshold=args.threshold)

        ens_dev_preds.append(dev_ens)
        ens_test_preds.append(test_ens)

        print(f"TCAG DEV : {fmt(tcag_dev_m)}")
        print(f"TCAG TEST: {fmt(tcag_test_m)}")
        print(f"MILR DEV : {fmt(milr_dev_m)}")
        print(f"MILR TEST: {fmt(milr_test_m)}")
        print(f"Best w_reg on DEV = {w_reg:.2f}")
        print(f"ENS  DEV : {fmt(dev_ens_m)}")
        print(f"ENS  TEST: {fmt(test_ens_m)}")

        seed_name = tcag_run.split("seed")[-1] if "seed" in tcag_run else tcag_run

        row = {
            "type": "single_seed",
            "seed": seed_name,
            "tcag_run": tcag_run,
            "milr_run": milr_run,
            "w_reg": w_reg,
            "cls_source": "tcag",
            "threshold": args.threshold,
            "tune_mode": args.tune_mode,
        }

        add_metrics_to_row(row, "tcag_dev", tcag_dev_m)
        add_metrics_to_row(row, "tcag_test", tcag_test_m)
        add_metrics_to_row(row, "milr_dev", milr_dev_m)
        add_metrics_to_row(row, "milr_test", milr_test_m)
        add_metrics_to_row(row, "ens_dev", dev_ens_m)
        add_metrics_to_row(row, "ens_test", test_ens_m)

        summary_rows.append(row)

        dev_ens.to_csv(
            output_dir / f"ensemble_dev_seed{seed_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        test_ens.to_csv(
            output_dir / f"ensemble_test_seed{seed_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # Seed-averaged TCAG, MILR, and ensemble predictions
    tcag_dev_avg = average_predictions(tcag_dev_preds)
    tcag_test_avg = average_predictions(tcag_test_preds)

    milr_dev_avg = average_predictions(milr_dev_preds)
    milr_test_avg = average_predictions(milr_test_preds)

    avg_dev_merged = merge_pair(tcag_dev_avg, milr_dev_avg)
    avg_test_merged = merge_pair(tcag_test_avg, milr_test_avg)

    best = tune_w_reg(avg_dev_merged, threshold=args.threshold, mode=args.tune_mode)
    w_reg = best["w_reg"]

    avg_dev_ens = apply_ensemble(avg_dev_merged, w_reg=w_reg, cls_mode="tcag")
    avg_test_ens = apply_ensemble(avg_test_merged, w_reg=w_reg, cls_mode="tcag")

    tcag_dev_avg_m = all_metrics(tcag_dev_avg, threshold=args.threshold)
    tcag_test_avg_m = all_metrics(tcag_test_avg, threshold=args.threshold)
    milr_dev_avg_m = all_metrics(milr_dev_avg, threshold=args.threshold)
    milr_test_avg_m = all_metrics(milr_test_avg, threshold=args.threshold)
    avg_dev_ens_m = all_metrics(avg_dev_ens, threshold=args.threshold)
    avg_test_ens_m = all_metrics(avg_test_ens, threshold=args.threshold)

    print("\n" + "=" * 80)
    print("SEED-AVERAGED ENSEMBLE")
    print(f"TCAG AVG DEV : {fmt(tcag_dev_avg_m)}")
    print(f"TCAG AVG TEST: {fmt(tcag_test_avg_m)}")
    print(f"MILR AVG DEV : {fmt(milr_dev_avg_m)}")
    print(f"MILR AVG TEST: {fmt(milr_test_avg_m)}")
    print(f"Best w_reg on AVG DEV = {w_reg:.2f}")
    print(f"ENS  AVG DEV : {fmt(avg_dev_ens_m)}")
    print(f"ENS  AVG TEST: {fmt(avg_test_ens_m)}")
    print("=" * 80)

    avg_dev_ens.to_csv(
        output_dir / "ensemble_dev_seedavg.csv", index=False, encoding="utf-8-sig"
    )
    avg_test_ens.to_csv(
        output_dir / "ensemble_test_seedavg.csv", index=False, encoding="utf-8-sig"
    )

    row = {
        "type": "seed_average",
        "seed": "avg",
        "tcag_run": "tcag_seed_average",
        "milr_run": "milr_seed_average",
        "w_reg": w_reg,
        "cls_source": "tcag_avg",
        "threshold": args.threshold,
        "tune_mode": args.tune_mode,
    }

    add_metrics_to_row(row, "tcag_dev", tcag_dev_avg_m)
    add_metrics_to_row(row, "tcag_test", tcag_test_avg_m)
    add_metrics_to_row(row, "milr_dev", milr_dev_avg_m)
    add_metrics_to_row(row, "milr_test", milr_test_avg_m)
    add_metrics_to_row(row, "ens_dev", avg_dev_ens_m)
    add_metrics_to_row(row, "ens_test", avg_test_ens_m)

    summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        output_dir / "ensemble_tcag_milr_summary.csv", index=False, encoding="utf-8-sig"
    )

    print("\nSaved:")
    print(output_dir / "ensemble_tcag_milr_summary.csv")
    print(output_dir / "ensemble_dev_seedavg.csv")
    print(output_dir / "ensemble_test_seedavg.csv")


if __name__ == "__main__":
    main()
