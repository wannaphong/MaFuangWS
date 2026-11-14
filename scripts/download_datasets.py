#!/usr/bin/env python3
"""Download all 6 Thai word segmentation datasets into data/raw/."""

import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def download_best2009() -> None:
    dest_dir = RAW_DIR / "best2009"
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "train-00000-of-00001.parquet"
    if target.exists():
        print("[best2009] Already exists, skipping.")
        return
    print("[best2009] Downloading train parquet from Hugging Face...")
    hf_hub_download(
        repo_id="nectec/best2009",
        filename="best2009/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir=str(dest_dir),
    )


def download_vistec() -> None:
    dest_dir = RAW_DIR / "OSKut"
    if dest_dir.exists():
        print("[vistec] Already exists, skipping.")
        return
    print("[vistec] Cloning mrpeerat/OSKut (VISTEC-TP-TH-2021)...")
    run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "https://github.com/mrpeerat/OSKut.git",
            str(dest_dir),
        ]
    )
    run(["git", "sparse-checkout", "set", "VISTEC-TP-TH-2021"], cwd=dest_dir)


def download_blackboard() -> None:
    dest_dir = RAW_DIR / "blackboard-treebank"
    if dest_dir.exists():
        print("[blackboard] Already exists, skipping.")
        return
    print("[blackboard] Cloning kaamanita/blackboard-treebank...")
    run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://bitbucket.org/kaamanita/blackboard-treebank.git",
            str(dest_dir),
        ]
    )


def download_wisesight() -> None:
    dest_dir = RAW_DIR / "wisesight-sentiment"
    if dest_dir.exists():
        print("[wisesight] Already exists, skipping.")
        return
    print("[wisesight] Cloning PyThaiNLP/wisesight-sentiment (word-tokenization)...")
    run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "https://github.com/PyThaiNLP/wisesight-sentiment.git",
            str(dest_dir),
        ]
    )
    run(["git", "sparse-checkout", "set", "word-tokenization"], cwd=dest_dir)


def download_orchid() -> None:
    dest_dir = RAW_DIR / "orchid"
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "orchid97.crp.utf"
    if target.exists():
        print("[orchid] Already exists, skipping.")
        return
    url = "https://github.com/wannaphong/corpus_mirror/releases/download/orchid-v1.0/orchid97.crp.utf"
    print(f"[orchid] Downloading {url}...")
    urllib.request.urlretrieve(url, target)


def download_tnhc() -> None:
    dest_dir = RAW_DIR / "tnhc"
    dest_dir.mkdir(parents=True, exist_ok=True)
    tar_path = dest_dir / "tnhc_v.1.0.tar.gz"
    if not tar_path.exists():
        url = "https://github.com/jitkapat/thailitcorpus/releases/download/v.1.0/tnhc_v.1.0.tar.gz"
        print(f"[tnhc] Downloading {url}...")
        urllib.request.urlretrieve(url, tar_path)
    marker = dest_dir / ".extracted"
    if not marker.exists():
        print("[tnhc] Extracting tnhc_v.1.0.tar.gz...")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(dest_dir)
        marker.touch()
    else:
        print("[tnhc] Already extracted, skipping.")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_best2009()
    download_vistec()
    download_blackboard()
    download_wisesight()
    download_orchid()
    download_tnhc()
    print("All datasets downloaded successfully.")


if __name__ == "__main__":
    main()
