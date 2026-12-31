# TCAG-Net

[English](README.md) · **简体中文**

TCAG-Net 以文本为主，通过门控机制融合语音和视觉特征，用于抑郁检测和 PHQ-8 总分估计。本仓库提供原始模型 **E** 和回顾性扩展模型 **X**，两者均从已对齐的访谈片段特征开始训练。

## 快速开始

建议使用 Python 3.13 创建独立虚拟环境。训练支持 CPU 和 CUDA，请根据硬件选择兼容的 PyTorch 版本。在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py
```

直接运行 `python run.py` 即可使用合成数据检查流程，无需下载访谈数据。程序在 CPU 上为 E 和 X 的每个分支、每个随机种子各训练一轮，检查集成结果，再重新加载 X 执行推理。运行结束后会清理临时输出。合成数据上的指标仅用于检查程序能否正常运行。

## 选择模型与准备输入

如果已有对齐的文本、语音和视觉特征，可先运行 **E**。如果还具备访谈级症状证据和训练集的自动转写文本证据，再运行 **X**。已有缓存证据时无需加载语言模型。

| 输入文件 | 形状或字段 | 用途 |
|---|---|---|
| `feature_index.csv` | `participant_id,segment_id,split` | 每个片段一行，划分为 train、dev、test |
| `text_features.npy` | N × 384 | MiniLM 文本向量 |
| `audio_features.npy` | N × 402 | 声学特征 |
| `visual_features.npy` | N × 885 | 视觉行为特征 |
| `labels_cls.npy`、`labels_reg.npy` | 各为长度 N 的一维数组 | 二分类标签和 0–24 分的 PHQ-8 总分 |
| `evidence.csv` | 每人一行，列名为 `participant_id` 和 `e1` 至 `e9` | X 使用的八项症状和整体困扰证据 |
| `alternate.csv` | 同上，仅包含有替代转写的训练受访者 | X 使用同一提示词从自动转写文本提取的证据 |

N 是片段总数。三种模态和标签必须与索引逐行对应，同一受访者的所有片段按时间排列、标签一致且只属于一个划分。症状证据按受访者编号关联，取值范围为 0–3。

## 使用已获授权的数据训练

请按[输入准备说明（英文）](docs/inputs.md)整理特征、标签和症状证据。每次训练都要指定一个尚不存在的输出目录。请将数据和运行结果保存在仓库之外。

```bash
python run.py --variant E --features ../private/features --output ../private/run-e
python run.py --variant X --features ../private/features --output ../private/run-x
```

如需单独训练基线模型，可运行以下命令。

```bash
python -m tcag.baseline --features ../private/features --output ../private/baseline
```

| 模块 | 实现文件 |
|---|---|
| 片段级模型 M 与受访者级多实例学习模型 MIL | `tcag/segment.py`、`tcag/mil.py` |
| 原始模型 E 的任务路由与集成 | `tcag/routing.py` |
| 教师模型蒸馏、症状证据投影与概率校准 | `tcag/distillation.py`、`tcag/inference.py`、`tcag/calibration.py` |
| 扩展模型 X 的评分与跨数据集迁移 | `tcag/extension.py`、`tcag/regression.py`、`tcag/transfer.py`、`tcag/alignment.py` |
| 可选的本地症状证据提取 | `extract.py`、`tcag/evidence.py`、`tcag/anchors.py` |

训练使用 42、123 和 2024 三个随机种子，参数见 [configs](configs/)。

- **原始模型 E** 对 M 的分类概率取平均，以 0.55 为分类阈值。回归分支的组合权重依据开发集 RMSE 确定。论文报告的实验最终仅使用 MIL 估分。跨种子平均后的预测保存在输出目录的 `E/` 子目录中。
- **扩展模型 X** 用教师模型的五折折外预测指导 M 训练，向 MIL 加入九维症状证据，并用训练集的三折折外预测拟合概率校准器。最终分类同时使用原始概率和校准概率。输出包括 `metrics.json` 和需保密的逐人预测文件。

## 使用 X 推理

```python
from tcag.extension import Predictor

model = Predictor("../private/run-x")
# 输入同一次访谈中已对齐、尚未标准化的三种模态特征，以及九个证据值
result = model.predict(text, audio, visual, evidence)
```

自动语音识别转写场景使用 `mode="asr"`。如需跨语言迁移到中文访谈，请先拟合可选的跨语言修正模块，再传入 `mode="bridge", second=second_evidence`。请仅加载来源可信的本地检查点。

### 如何读取输出

| 返回字段 | 含义 |
|---|---|
| `raw` | M 分支输出的跨种子平均概率 |
| `calibrated` | 融入症状证据并校准后的平均概率 |
| `positive` | 应用当前路由规则后的二分类结果，1 表示阳性 |
| `score` | 修正后的 PHQ-8 估计总分 |

默认情况下，校准概率达到 0.50，或原始概率达到 0.55 且校准概率达到 0.20，模型就判为阳性。自动转写场景还有额外校验。评估分类时请直接使用 `positive`，从 `score` 重新划分会改变判定规则。

### 复现检查

- 只验证程序时，可用 `python run.py --variant E` 或 `python run.py --variant X` 单独检查一条路径。
- 复用 X 时，请一并保留输出目录中的 `M/`、`MIL/`、`state.json` 和 `stats.npz`，避免混用不同训练批次的模型和归一化参数。
- 运行中文迁移前，需额外准备 `second.csv`、`items.csv` 和 `anchors.npy`。具体格式和本地提取命令见[输入指南](docs/inputs.md)。

## 适用范围与结果解释

研究过程中多次查看了 DAIC-WOZ 官方划分的结果，因此 X 的表现属于回顾性评估。比较分类成绩时，请区分阳性类别 F1、宏平均 F1 和加权 F1。逐次计算指标再取平均，与先集成多个种子的预测再计算指标，含义也不同。轻量预测网络的计时不包含上游编码和实时症状证据提取。

本仓库提供特征级实现，不包含原始数据预处理、已训练权重、数据集、逐人输出或探索性参数搜索。请向相应数据提供方申请访谈语料访问许可。本项目仅供科研使用。
