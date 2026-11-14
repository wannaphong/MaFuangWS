#!/usr/bin/env python3
"""Train a Thai word segmentation CRF model using bact/nlp-thai and python-crfsuite."""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import pycrfsuite

ROOT_DIR = Path(__file__).resolve().parent.parent
NLP_THAI_DIR = ROOT_DIR / "nlp-thai"
PREP_DIR = ROOT_DIR / "data" / "prepared"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "crf-wordseg.model"

# nlp-thai/crf_wordseg_util.py loads data/dict-th.txt relative to CWD at import time
os.chdir(NLP_THAI_DIR)
sys.path.insert(0, str(NLP_THAI_DIR))
import crf_wordseg_make_train  # noqa: E402
import crf_wordseg_util  # noqa: E402

os.chdir(ROOT_DIR)


def _process_line(line: str, ngram: int):
    line = line.strip()
    if not line:
        return None
    tuples = crf_wordseg_make_train.best_corpus_text_to_tuples(line)
    if not tuples:
        return None
    labels = crf_wordseg_make_train.get_labels(tuples)
    text = crf_wordseg_util.remove_best_corpus_labels(line)
    if len(text) != len(labels):
        return None
    features = crf_wordseg_util.extract_features(text, ngram)
    return features, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train python-crfsuite word segmentation model")
    parser.add_argument("-n", "--ngram", type=int, default=crf_wordseg_util.DEFAULT_NGRAM)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--c1", type=float, default=0.1)
    parser.add_argument("--c2", type=float, default=1e-3)
    parser.add_argument("--min-freq", type=float, default=5.0)
    parser.add_argument("--max-iterations", type=int, default=200)
    args = parser.parse_args()

    input_files = sorted(glob.glob(str(PREP_DIR / "*.txt")))
    if not input_files:
        raise FileNotFoundError(f"No prepared .txt files found in {PREP_DIR}")

    print(f"Found {len(input_files)} prepared dataset files:")
    for fp in input_files:
        print(f"  - {fp}")

    trainer = pycrfsuite.Trainer(verbose=True)
    trainer.set_params(
        {
            "c1": args.c1,
            "c2": args.c2,
            "feature.minfreq": args.min_freq,
            "max_iterations": args.max_iterations,
            "feature.possible_transitions": True,
        }
    )

    start_time = time.time()
    total_lines = 0
    for fp in input_files:
        file_lines = 0
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                result = _process_line(line, args.ngram)
                if result is None:
                    continue
                features, labels = result
                trainer.append(features, labels)
                file_lines += 1
        total_lines += file_lines
        print(f"Loaded {file_lines} sentences from {Path(fp).name}")

    print(f"Total sentences loaded: {total_lines}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training model -> {args.output}")
    trainer.train(str(args.output))

    elapsed = crf_wordseg_util.elasped_time(start_time, time.time())
    print(f"Training complete in {elapsed}")


if __name__ == "__main__":
    main()
