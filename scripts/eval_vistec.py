import operator
import os
import re
import sys
import time
import urllib.request
from itertools import accumulate
from pathlib import Path

import pycrfsuite

ROOT_DIR = Path(__file__).resolve().parent.parent
NLP_THAI_DIR = ROOT_DIR / "nlp-thai"
os.chdir(NLP_THAI_DIR)
sys.path.insert(0, str(NLP_THAI_DIR))
import crf_wordseg_util


def clean_vistec_line(line: str) -> str:
    # Strip XML-like annotation tags (<ne>, </ne>, <compound>, </compound>, <msp ...>, </msp>, etc.)
    cleaned = re.sub(r"<[^>]+>", "", line.strip())
    # Collapse multiple pipes if any
    cleaned = re.sub(r"\|+", "|", cleaned).strip("|")
    return cleaned


def preprocess_attacut(sentence_lines):
    x = []
    y = []
    for sentence in sentence_lines:
        x.append(sentence.replace("|", ""))
        sentence = "|" + sentence
        y_char = []
        for idx in range(1, len(sentence)):
            current_char = sentence[idx]
            before_char = sentence[idx - 1]
            if current_char == "|":
                continue
            target = 1 if before_char == "|" else 0
            y_char.append(target)
        y.append(y_char)
    return x, y


def char_eval_function(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fscore = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return fscore, precision, recall


def word_eval_function(train: list, test: list):
    train_acc = [*accumulate(map(len, train), func=operator.add)]
    test_acc = [*accumulate(map(len, test), func=operator.add)]
    train_set = set(zip([0, *train_acc], train_acc))
    test_set = set(zip([0, *test_acc], test_acc))
    correct = len(train_set & test_set)
    pre = correct / len(train) if train else 0.0
    re = correct / len(test) if test else 0.0
    try:
        f1 = (2 * pre * re) / (pre + re)
    except ZeroDivisionError:
        f1 = 0.0
    return f1, pre, re


def tokenize(tagger, text: str):
    text_features = crf_wordseg_util.extract_features(text)
    delimiters = tagger.tag(text_features)
    tokens = []
    token = ""
    for i, c in enumerate(text):
        if delimiters[i] == "B":
            if token:
                tokens.append(token)
            token = ""
        token += c
    if token:
        tokens.append(token)
    return tokens


def main():
    model_path = ROOT_DIR / "models/crf-wordseg.model"
    test_path = Path(os.path.join(ROOT_DIR,"testset","vistec_test.txt"))
    if not test_path.exists():
        url = "https://raw.githubusercontent.com/mrpeerat/OSKut/main/VISTEC-TP-TH-2021/test/VISTEC-TP-TH-2021_test_proprocessed.txt"
        urllib.request.urlretrieve(url, test_path)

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

    # Concatenate with '|' as in sefr_cut.evaluation(x_true, x_pred, sep='|')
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
