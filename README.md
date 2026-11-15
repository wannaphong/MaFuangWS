# MaFuangWS

MaFuangWS (มะเฟืองWS) is a Thai word segmentation using Conditional Random Fields (CRF) built on `pycrfsuite`.

Apache-2.0 license

## Scripts

- `scripts/download_datasets.py` — Download training datasets
- `scripts/prepare_datasets.py` — Prepare datasets for training
- `scripts/train.py` — Train the CRF word segmentation model (`models/crf-wordseg.model`)
- `scripts/eval_vistec.py` — Evaluate on VISTEC-TP-TH-2021 test set (`testset/vistec_test.txt`)
- `scripts/eval_testset_01.py` — Evaluate on `testset/testset_01.txt`

## Evaluation Results

Model: `models/crf-wordseg.model`

| Test Set | Sentences | Time | Char F1 (P / R) | Word F1 (P / R) |
| --- | ---: | ---: | --- | --- |
| `testset/vistec_test.txt` | 10,000 | 31.14s | 0.9509 (0.9314 / 0.9711) | 0.8745 (0.8932 / 0.8567) |
| `testset/testset_01.txt` | 2,252 | 5.41s | 0.9638 (0.9548 / 0.9730) | 0.9066 (0.9152 / 0.8981) |

### Running Evaluations

```bash
python3 scripts/eval_vistec.py
python3 scripts/eval_testset_01.py
```
