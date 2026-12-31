"""Run the original (E) or symptom-informed (X) workflow on aligned features."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from tcag import data, distillation, extension, mil, routing, segment

CONFIG = Path(__file__).resolve().parent / "configs"
SEEDS = (42, 123, 2024)


def settings(k):
    return json.loads((CONFIG / f"{k}.json").read_text(encoding="utf8"))


def prepare(folder, frame, evidence, tmp, out):
    ids = frame.participant_id
    train = frame.split.eq("train").to_numpy()
    extra = evidence.loc[ids].to_numpy(dtype="float32")
    frame[data.KEYS].to_csv(tmp / "feature_index.csv", index=False)
    stats = {}
    for k in (*data.MODALITIES, "evidence"):
        a = (
            extra
            if k == "evidence"
            else np.load(folder / f"{k}_features.npy").astype("float32")
        )
        if k != "evidence":
            np.save(tmp / f"{k}_features.npy", np.c_[a, extra] if k == "text" else a)
        mu = a[train].mean(0)
        sd = a[train].std(0)
        sd[sd < 1e-6] = 1.0
        stats[k + "_mu"] = mu
        stats[k + "_sd"] = sd
    for k in ("labels_reg", "labels_cls"):
        np.save(tmp / f"{k}.npy", np.load(folder / f"{k}.npy"))
    np.savez(out / "stats.npz", **stats)


def evaluate_x(out, role, state, ev):
    def predictions(branch, seed):
        f = out / branch / f"seed{seed}" / f"{role}_participant_predictions.csv"
        return (
            pd.read_csv(f)
            .set_index("participant_id", verify_integrity=True)
            .sort_index()
        )

    rows = [(predictions("M", s), predictions("MIL", s)) for s in state["seeds"]]
    result = rows[0][0][["y_cls", "y_reg"]].copy()
    for pair in rows:
        for d in pair:
            np.testing.assert_array_equal(d.index, result.index)
            np.testing.assert_allclose(d[["y_cls", "y_reg"]], result)
    raw = [a.cls_prob for a, _ in rows]
    scores = [b.reg_pred for _, b in rows]
    pred = extension.predict(raw, scores, ev.loc[result.index].values, state)
    result = result.assign(**pred)
    result.to_csv(out / f"{role}_predictions.csv")
    return segment.combined_metrics(
        result.y_reg.values,
        result.score.values,
        result.y_cls.values,
        result.positive.values,
    )


def experiment(folder, out, variant, device, demo=False):
    frame = data.validate(folder)
    use_x = variant == "X"
    if use_x:
        ids = frame.participant_id.unique()
        ev = data.read_evidence(folder / "evidence.csv", ids)
        alt = data.read_evidence(folder / "alternate.csv")
        labels = (
            frame.loc[frame.split == "train"]
            .drop_duplicates("participant_id")
            .set_index("participant_id")
            .sort_index()
        )
        bundle = segment.load_features(folder)
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        if use_x:
            state = extension.fit(
                bundle, labels, ev, alt, SEEDS, settings("M"), device, 1 if demo else 12
            )
            if any(
                (folder / f).exists()
                for f in ["second.csv", "items.csv", "anchors.npy"]
            ):
                state["bridge"] = extension.fit_optional_bridge(folder, labels, ev)
            soft = distillation.teacher(labels.index.values, ev, labels.phq8_binary)
            prepare(folder, frame, ev, tmp, out)
            (out / "state.json").write_text(
                json.dumps(state, allow_nan=False), encoding="utf8"
            )
        for key, module in [("M", segment), ("MIL", mil)]:
            for seed in SEEDS:
                args = (
                    segment.build_arg_parser() if key == "M" else mil.build_parser()
                ).parse_args([])
                path = tmp if key == "MIL" and use_x else folder
                vars(args).update(
                    settings(key),
                    features_dir=str(path),
                    seed=seed,
                    output_dir=str(out / key),
                    run_name=f"seed{seed}",
                )
                args.device = device
                if demo:
                    args.epochs = 1
                if key == "M":
                    module.run(args, soft_targets=soft if use_x else None)
                else:
                    module.run(
                        args,
                        model_class=distillation.SymptomMIL if use_x else mil.TCAGMIL,
                    )
    if use_x:
        metrics = {role: evaluate_x(out, role, state, ev) for role in ("dev", "test")}
        (out / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8"
        )
        print(metrics)
        if demo:
            api = extension.Predictor(out)
            expected = pd.read_csv(out / "test_predictions.csv").iloc[0]
            i = int(expected.participant_id)
            mask = frame.participant_id == i
            args = [x[mask] for x in [bundle.text, bundle.audio, bundle.visual]]
            actual = api.predict(*args, ev.loc[i].values)
            for k, v in actual.items():
                np.testing.assert_allclose(v, expected[k], atol=2e-5)
            api.predict(*args, ev.loc[i].values, mode="asr")
    else:
        names = ",".join(f"seed{s}" for s in SEEDS)
        routing.main(
            [
                "--tcag_base",
                str(out / "M"),
                "--milr_base",
                str(out / "MIL"),
                "--tcag_runs",
                names,
                "--milr_runs",
                names,
                "--output_dir",
                str(out / "E"),
            ]
        )
        df = pd.read_csv(out / "E/ensemble_test_seedavg.csv")
        if (
            not df.participant_id.is_unique
            or not np.isfinite(df[["cls_prob", "reg_pred"]]).all().all()
            or len(df) != frame.loc[frame.split == "test", "participant_id"].nunique()
        ):
            raise ValueError("Incomplete ensemble outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        help="Private input folder. Omit for the synthetic CPU check.",
    )
    parser.add_argument("--output", type=Path, help="New private run folder")
    parser.add_argument("--variant", choices=["E", "X"])
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.features is not None:
        if not args.output or not args.variant:
            parser.error("Specify --output and --variant with --features")
        experiment(args.features, args.output, args.variant, args.device)
    else:
        if args.output:
            parser.error("Use --output only with private features")
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data.synthetic(folder)
            for variant in [args.variant] if args.variant else ["E", "X"]:
                experiment(folder, folder / variant, variant, "cpu", True)
                print(f"Synthetic {variant} check passed")


if __name__ == "__main__":
    main()
