import sys
import time
from pathlib import Path

import pycrfsuite

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_vistec import (
    ROOT_DIR,
    char_eval_function,
    clean_vistec_line,
    preprocess_attacut,
    tokenize,
    word_eval_function,
)


def main():
    model_path = ROOT_DIR / "models/crf-wordseg.model"
    test_path = ROOT_DIR / "testset/testset_01.txt"

    tagger = pycrfsuite.Tagger()
    tagger.open(str(model_path))

    lines = [
        clean_vistec_line(line)
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    t0 = time.time()
    x_true_list = []
    x_pred_list = []
    for line in lines:
        raw_text = line.replace("|", "")
        if not raw_text:
            continue
        pred_tokens = tokenize(tagger, raw_text)
        x_true_list.append(line)
        x_pred_list.append("|".join(pred_tokens))

    elapsed = time.time() - t0

    x_true_1d = ["|".join(x_true_list)]
    x_pred_1d = ["|".join(x_pred_list)]

    _, y_true_boolean = preprocess_attacut(x_true_1d)
    _, y_pred_boolean = preprocess_attacut(x_pred_1d)

    char_f1, char_p, char_r = char_eval_function(y_true_boolean[0], y_pred_boolean[0])
    word_f1, word_p, word_r = word_eval_function(
        x_true_1d[0].split("|"), x_pred_1d[0].split("|")
    )

    print(f"Evaluated {len(x_true_list)} sentences in {elapsed:.2f}s")
    print(f"Char-level -> F1: {char_f1:.4f} (P: {char_p:.4f}, R: {char_r:.4f})")
    print(f"Word-level -> F1: {word_f1:.4f} (P: {word_p:.4f}, R: {word_r:.4f})")


if __name__ == "__main__":
    main()
