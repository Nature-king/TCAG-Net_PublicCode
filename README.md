# TCAG-Net

**English** · [简体中文](README.zh-CN.md)

Text-anchored gated multimodal learning for depression detection and PHQ-8 score estimation. This repository starts from aligned segment features. It contains the original E system and the retrospective X extension.

## Quick start

Use Python 3.13 in a fresh virtual environment. The main workflow runs on CPU or CUDA. Install a compatible PyTorch build for your hardware.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
```

Without arguments, the runner builds synthetic interviews, trains both systems for one epoch per branch and seed on CPU, checks ensemble outputs and reloads X for inference. Temporary outputs are deleted. These numbers have no scientific meaning.

## Choose a model and prepare inputs

Start with **E** if you have aligned text, audio and visual features. Use **X** when you also have interview-level symptom evidence and evidence from alternative training transcripts. Cached evidence lets you train X without loading a language model.

| File | Shape or fields | Purpose |
|---|---|---|
| `feature_index.csv` | `participant_id,segment_id,split` | One row per segment with train, dev or test membership |
| `text_features.npy` | N × 384 | MiniLM embeddings |
| `audio_features.npy` | N × 402 | Acoustic features |
| `visual_features.npy` | N × 885 | Visual behavior features |
| `labels_cls.npy`, `labels_reg.npy` | Two vectors of length N | Binary labels and PHQ-8 totals from 0 to 24 |
| `evidence.csv` | One row per person with `participant_id` and `e1` through `e9` | X evidence for eight symptoms and overall distress |
| `alternate.csv` | Same schema for the training subset with alternate transcripts | X evidence from automatic transcripts using the same first prompt |

N counts segments. Align all three feature matrices and both label vectors with the index. Keep each participant's segments in chronological order within one split and repeat the same labels across their segments. Evidence values range from 0 to 3 and are matched by participant ID.

## Train with authorized inputs

```bash
python run.py --variant E --features ../private/features --output ../private/run-e
python run.py --variant X --features ../private/features --output ../private/run-x
```

Use a fresh output directory for each run. See [input preparation](docs/inputs.md) for the file contract. Keep data and all run folders outside this repository. The optional independent baseline runs via `python -m tcag.baseline --features ../private/features --output ../private/baseline`.

| Component | Implementation |
|---|---|
| Segment model M and participant model MIL | tcag/segment.py, tcag/mil.py |
| Original ensemble E | tcag/routing.py |
| Teacher, symptom projection and calibration | tcag/distillation.py, tcag/inference.py, tcag/calibration.py |
| X scoring and transfer | tcag/extension.py, tcag/regression.py, tcag/transfer.py, tcag/alignment.py |
| Optional local evidence extraction | extract.py, tcag/evidence.py, tcag/anchors.py |

Training uses seeds 42, 123 and 2024 and the settings in configs. E thresholds mean M probability at 0.55 and selects the regression mixture on development RMSE. The reported run selected MIL alone. X distills fivefold teacher predictions into M, adds nine evidence features to MIL and fits probability calibration on threefold training predictions. The final classifier uses raw and calibrated probabilities. X writes metrics.json and private participant predictions. E writes seed-averaged predictions under E/.

### Inference with X

```python
from tcag.extension import Predictor

model = Predictor("../private/run-x")
# One interview, aligned unnormalized arrays and nine evidence values
result = model.predict(text, audio, visual, evidence)
```

The ASR route uses `mode="asr"`. For Chinese transfer use `mode="bridge", second=second_evidence` after fitting the optional bridge. Use only trusted local checkpoints.

### Read the prediction

| Field | Meaning |
|---|---|
| `raw` | M probability averaged across seeds |
| `calibrated` | Mean calibrated probability after combining M with symptom evidence |
| `positive` | Final decision for the selected route, with 1 indicating a positive screen |
| `score` | Adjusted PHQ-8 total estimate |

The default rule accepts a calibrated probability of at least 0.50, or a raw probability of at least 0.55 together with a calibrated probability of at least 0.20. The ASR route adds a further check. Evaluate classification using `positive`. Thresholding `score` would change the decision rule.

### Reproduction checks

- Run `python run.py --variant E` or `python run.py --variant X` without feature paths to check one workflow on synthetic data.
- For X inference, keep `M/`, `MIL/`, `state.json` and `stats.npz` together from the same training run. The normalizers and checkpoints must match.
- Chinese transfer also requires `second.csv`, `items.csv` and `anchors.npy`. See the [input guide](docs/inputs.md) for file formats and offline extraction commands.

## Scope

The official DAIC-WOZ partitions were repeatedly examined during development. The X results are retrospective. Compare positive-class F1 separately from macro or weighted F1, and distinguish seed averages from ensembles. The compact predictor timings exclude upstream encoders and online evidence extraction.

This feature-level release excludes raw preprocessing, fitted weights, datasets, participant outputs and exploratory sweeps. It grants no access to any interview corpus. Obtain permission from the relevant providers. Research use only.
