#!/usr/bin/env python3
"""Prepare all 6 Thai word segmentation datasets (train set only) into BEST |-separated format."""

import glob
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PREP_DIR = ROOT_DIR / "data" / "prepared"


def write_lines(out_path: Path, lines: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in lines:
            line = line.strip()
            if line:
                f.write(line + "\n")
    print(f"Wrote {len(lines)} lines -> {out_path}")


def prepare_best2009() -> None:
    parquet_path = RAW_DIR / "best2009" / "best2009" / "train-00000-of-00001.parquet"
    table = pq.read_table(parquet_path, columns=["char", "is_beginning"])
    lines = []
    for chars, begins in zip(table["char"].to_pylist(), table["is_beginning"].to_pylist()):
        tokens = []
        buf = []
        for c, b in zip(chars, begins):
            if c == "\n":
                continue
            if b == 1 and buf:
                tokens.append("".join(buf))
                buf = []
            buf.append(c)
        if buf:
            tokens.append("".join(buf))
        if tokens:
            lines.append("|".join(tokens))
    write_lines(PREP_DIR / "best2009.txt", lines)


def prepare_vistec() -> None:
    in_path = RAW_DIR / "OSKut" / "VISTEC-TP-TH-2021" / "train" / "VISTEC-TP-TH-2021_train_proprocessed.txt"
    tag_re = re.compile(r"</?(?:ne|msp|compound)(?:\s+[^>]*)?>")
    lines = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = tag_re.sub("", line.strip())
            if cleaned:
                lines.append(cleaned)
    write_lines(PREP_DIR / "vistec.txt", lines)


def prepare_blackboard() -> None:
    conll_files = sorted(glob.glob(str(RAW_DIR / "blackboard-treebank" / "thai10" / "section_*.conll")))
    lines = []
    for fp in conll_files:
        tokens = []
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("#"):
                    continue
                if not line.strip():
                    if tokens:
                        lines.append("|".join(tokens))
                        tokens = []
                    continue
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1]:
                    tokens.append(parts[1])
        if tokens:
            lines.append("|".join(tokens))
    write_lines(PREP_DIR / "blackboard.txt", lines)


def prepare_wisesight() -> None:
    in_path = RAW_DIR / "wisesight-sentiment" / "word-tokenization" / "wisesight-1000-samples-tokenised.label"
    lines = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
    write_lines(PREP_DIR / "wisesight.txt", lines)


def prepare_orchid() -> None:
    in_path = RAW_DIR / "orchid" / "orchid97.crp.utf"
    lines = []
    tokens = []
    with open(in_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if not line or line.startswith("%") or line.startswith("#"):
                continue
            if line.endswith("//"):
                if tokens:
                    lines.append("|".join(tokens))
                    tokens = []
                continue
            if "/" in line:
                word, _pos = line.rsplit("/", 1)
                if word == "<space>":
                    word = " "
                elif word.startswith("<") and word.endswith(">"):
                    continue
                if word:
                    tokens.append(word)
    if tokens:
        lines.append("|".join(tokens))
    write_lines(PREP_DIR / "orchid.txt", lines)


def prepare_tnhc() -> None:
    json_files = sorted(glob.glob(str(RAW_DIR / "tnhc" / "*.json")))
    skip_tokens = {"<p>", "</p>", "<s>", "</s>"}
    lines = []
    for fp in json_files:
        for enc in ("utf-8", "cp874", "latin-1"):
            try:
                with open(fp, "r", encoding=enc) as f:
                    data = json.load(f)
                break
            except UnicodeDecodeError:
                continue
        for sent in data:
            tokens = []
            for tok in sent:
                tok = tok.lstrip("\ufeff")
                if not tok or tok in skip_tokens:
                    continue
                tokens.append(tok)
            if tokens:
                lines.append("|".join(tokens))
    write_lines(PREP_DIR / "tnhc.txt", lines)


def main() -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    prepare_best2009()
    prepare_vistec()
    prepare_blackboard()
    prepare_wisesight()
    prepare_orchid()
    prepare_tnhc()
    print("All datasets prepared successfully.")


if __name__ == "__main__":
    main()
