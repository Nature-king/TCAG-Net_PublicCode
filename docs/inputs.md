# Private input contract

Supply aligned arrays with one row per segment in feature_index.csv order. Use integer participant and segment IDs, unique pairs and exactly one split per participant. Use train, dev and test. Keep each interview in temporal order.

| File | Contents |
|---|---|
| feature_index.csv | participant_id, segment_id, split |
| text_features.npy | N × 384 MiniLM embeddings |
| audio_features.npy | N × 402 acoustic features |
| visual_features.npy | N × 885 visual features |
| labels_cls.npy | N binary labels |
| labels_reg.npy | N integer PHQ-8 totals from 0 to 24 |

Use finite numeric arrays and repeat each participant label across their segments. Normalizers fit only training rows.

## Additional X inputs

Each evidence CSV has columns participant_id,e1,e2,e3,e4,e5,e6,e7,e8,e9. Values are expected ratings in [0,3] for the eight symptoms in questionnaire order and overall distress. Provide evidence.csv for all participants and alternate.csv for the training subset with alternate ASR transcripts. The latter contains first-prompt evidence on alternate text. Keep a minimum of eight training participants per class and include scores of at least 15.

Optional bilingual training requires three more files together. Provide second.csv for all training participants from the second prompt on their original text, items.csv with participant_id and i1 through i8 for training only (ratings 0–3, blank for missing), and anchors.npy of shape (2,24,2,9) from synthetic bilingual pairs. Include both 10–14 and 15+ scores. At transfer, fit tcag.alignment.fit_projection on paired multilingual and original source training embeddings and apply project to target embeddings. Use impute_visual with the source mean for unavailable visual dimensions. No target labels are needed for prediction.

## Optional local extraction

Use a compatible CUDA GPU and a trusted local Qwen3-4B-Instruct-2507 BF16 sharded checkpoint. The loader quantizes locally to NF4. Each private transcript CSV must contain participant_id,segment_id,text with only respondent speech. Use first for both original and alternate inputs, second for the Chinese prompt and anchors for the synthetic pairs.

```bash
python -m pip install -r requirements-evidence.txt
python extract.py --model ../private/qwen --view first --transcripts ../private/original.csv --output ../private/features/evidence.csv
python extract.py --model ../private/qwen --view first --transcripts ../private/asr.csv --output ../private/features/alternate.csv
python extract.py --model ../private/qwen --view second --transcripts ../private/train.csv --output ../private/features/second.csv
python extract.py --model ../private/qwen --view anchors --output ../private/features/anchors.npy
```

Keep all outputs private. The extraction module uses local files and does not call a paid API.
