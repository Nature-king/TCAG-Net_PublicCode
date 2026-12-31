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

## Scope

The official DAIC-WOZ partitions were repeatedly examined during development. The X results are retrospective. Compare positive-class F1 separately from macro or weighted F1, and distinguish seed averages from ensembles. The compact predictor timings exclude upstream encoders and online evidence extraction.

This feature-level release excludes raw preprocessing, fitted weights, datasets, participant outputs and exploratory sweeps. It grants no access to any interview corpus. Obtain permission from the relevant providers. Research use only.
