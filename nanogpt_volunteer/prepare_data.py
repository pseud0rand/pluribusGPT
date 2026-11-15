"""
Prepare training data. Downloads tiny shakespeare by default and tokenizes
at the character level, writing train.bin, val.bin, and meta.pkl.

Usage:
  python -m nanogpt_volunteer prepare [--data_dir DIR] [--input_file PATH]
"""
import argparse
import os
import pickle
import urllib.request
from pathlib import Path

import numpy as np

SHAKESPEARE_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def prepare(data_dir: str, input_file: str | None = None, val_fraction: float = 0.1):
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if input_file:
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"Loaded {len(text):,} chars from {input_file}")
    else:
        dest = out_dir / 'input.txt'
        if not dest.exists():
            print(f"Downloading tiny shakespeare to {dest}...")
            urllib.request.urlretrieve(SHAKESPEARE_URL, str(dest))
        with open(dest, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"Dataset: {len(text):,} chars")

    chars = sorted(set(text))
    vocab_size = len(chars)
    print(f"Vocab size: {vocab_size}")

    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}

    data = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = int(len(data) * (1 - val_fraction))
    train_data = data[:n]
    val_data = data[n:]
    print(f"Train: {len(train_data):,} tokens, Val: {len(val_data):,} tokens")

    train_data.tofile(str(out_dir / 'train.bin'))
    val_data.tofile(str(out_dir / 'val.bin'))

    meta = {'vocab_size': vocab_size, 'itos': itos, 'stoi': stoi}
    with open(out_dir / 'meta.pkl', 'wb') as f:
        pickle.dump(meta, f)

    print(f"Data written to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Prepare training data')
    parser.add_argument('--data_dir', default='data/shakespeare_char')
    parser.add_argument('--input_file', default=None,
                        help='Path to custom text file (skips download)')
    parser.add_argument('--val_fraction', type=float, default=0.1)
    args = parser.parse_args()
    prepare(args.data_dir, args.input_file, args.val_fraction)


if __name__ == '__main__':
    main()
