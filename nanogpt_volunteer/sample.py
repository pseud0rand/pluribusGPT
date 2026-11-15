"""
Sample text from a trained checkpoint.

Usage:
  python -m nanogpt_volunteer sample [options]
"""
import argparse
import os
import pickle
from pathlib import Path

import torch

from .model import GPT, GPTConfig


def main():
    parser = argparse.ArgumentParser(description='Sample from a pluribusGPT checkpoint')
    parser.add_argument('--checkpoint', default='out-volunteer/ckpt.pt')
    parser.add_argument('--data_dir', default='data/shakespeare_char')
    parser.add_argument('--start', default='\n', help='Seed text')
    parser.add_argument('--num_samples', type=int, default=3)
    parser.add_argument('--max_new_tokens', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=200)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = args.device
    checkpoint = torch.load(args.checkpoint, map_location=device)

    config = GPTConfig(**checkpoint['model_args'])
    model = GPT(config)
    state_dict = checkpoint['model']
    unwanted = '_orig_mod.'
    state_dict = {k[len(unwanted):] if k.startswith(unwanted) else k: v
                  for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    meta_path = Path(args.data_dir) / 'meta.pkl'
    if meta_path.exists():
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        stoi = meta['stoi']
        itos = meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
    else:
        import tiktoken
        enc = tiktoken.get_encoding('gpt2')
        encode = lambda s: enc.encode(s, allowed_special={'<|endoftext|>'})
        decode = lambda l: enc.decode(l)

    start_ids = encode(args.start)
    x = torch.tensor(start_ids, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        for i in range(args.num_samples):
            y = model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
            print(decode(y[0].tolist()))
            print('---')


if __name__ == '__main__':
    main()
