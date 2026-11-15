# pluribusGPT

Distributed volunteer computing for training a GPT language model, built on top of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT).

Connected users share their CPU or GPU resources to collaboratively train a character-level GPT model — no shared filesystem or special networking required.

```
┌─────────────────────────────────────────────────────┐
│                    Coordinator                       │
│  - Holds authoritative model weights                │
│  - Distributes batches to volunteers                │
│  - Aggregates gradients & steps AdamW optimizer     │
│  - Saves checkpoints                               │
└──────────────┬──────────────────────────────────────┘
               │  TCP  (host:9876)
       ┌───────┴───────┐
       ▼               ▼
  Volunteer A     Volunteer B       ...
  (CPU/GPU)       (CPU/GPU)
  computes        computes
  gradients       gradients
```

## Architecture

**Parameter Server model:**
1. Coordinator initializes or resumes a GPT model and starts a TCP server.
2. Each volunteer connects, sends `REGISTER`, receives `WELCOME` with the current model weights.
3. Coordinator sends a `BATCH` (token ids) to all volunteers.
4. Each volunteer computes gradients via a forward+backward pass and returns them as `GRADIENTS`.
5. Coordinator waits for `min_volunteer_responses` gradients, averages them, clips, and applies AdamW.
6. Periodically broadcasts updated weights (`WEIGHT_UPDATE`) to all volunteers.
7. Volunteers reconnect automatically if the connection drops.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data (tiny shakespeare, character-level)

```bash
python -m nanogpt_volunteer prepare
```

This downloads ~1 MB of Shakespeare text and writes `data/shakespeare_char/{train,val}.bin`.

### 3. Start the coordinator

```bash
python -m nanogpt_volunteer coordinator \
    --host 0.0.0.0 \
    --port 9876 \
    --n_layer 6 --n_head 6 --n_embd 384 \
    --max_iters 5000
```

The coordinator waits until at least one volunteer connects before training begins.

### 4. Connect volunteers (from any machine)

```bash
python -m nanogpt_volunteer volunteer \
    --host <coordinator-ip> \
    --port 9876
```

Volunteers automatically reconnect if the coordinator restarts or the network hiccups.

### 5. Sample from a trained checkpoint

```bash
python -m nanogpt_volunteer sample \
    --checkpoint out-volunteer/ckpt.pt \
    --start "To be or not to be" \
    --max_new_tokens 200
```

## Coordinator Options

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `0.0.0.0` | Bind address |
| `--port` | `9876` | TCP port |
| `--data_dir` | `data/shakespeare_char` | Where train/val .bin files live |
| `--out_dir` | `out-volunteer` | Checkpoint output directory |
| `--block_size` | `256` | Context window length |
| `--n_layer` | `6` | Transformer layers |
| `--n_head` | `6` | Attention heads |
| `--n_embd` | `384` | Embedding dimension |
| `--batch_size` | `12` | Batch size sent to volunteers |
| `--max_iters` | `5000` | Total training iterations |
| `--learning_rate` | `1e-3` | Peak learning rate |
| `--min_volunteer_responses` | `1` | Minimum gradients per round |
| `--volunteer_timeout` | `120` | Seconds to wait for responses |
| `--weight_broadcast_interval` | `10` | Iters between weight syncs |

## Volunteer Options

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | *(required)* | Coordinator hostname or IP |
| `--port` | `9876` | Coordinator TCP port |
| `--device` | auto | `cuda` or `cpu` |

## How It Works

### Wire Protocol

All messages use a binary framing over TCP:

```
[4 bytes: total length (big-endian)]
[1 byte:  message type]
[4 bytes: metadata length]
[4 bytes: payload length]
[N bytes: msgpack metadata]
[M bytes: zlib-compressed tensor payload]
```

Model weights and gradients are serialized with `torch.save` then zlib-compressed (level 1 for speed) before transmission.

### Fault Tolerance

- Volunteers can join or leave at any time.
- If fewer than `min_volunteer_responses` gradients arrive within `volunteer_timeout` seconds, the round is skipped (no optimizer step).
- Gradients containing NaN or Inf are silently discarded.
- Heartbeat pings (every 30s) detect stale connections.
- Volunteers reconnect with exponential backoff (up to 60s).

### Learning Rate Schedule

Cosine decay with linear warmup, matching nanoGPT defaults:
- Warmup: `warmup_iters` steps
- Decay to `min_lr` over `lr_decay_iters` steps

## Custom Data

Point `prepare` at any UTF-8 text file for character-level tokenization:

```bash
python -m nanogpt_volunteer prepare \
    --input_file /path/to/my_corpus.txt \
    --data_dir data/my_corpus
```

Then start the coordinator with `--data_dir data/my_corpus`.

## Running Tests

```bash
pip install pytest pytest-asyncio
pytest nanogpt_volunteer/test_integration.py -v
```

## Project Structure

```
pluribusGPT/
├── nanogpt_volunteer/
│   ├── model.py          # GPT model (from karpathy/nanoGPT)
│   ├── protocol.py       # Binary wire protocol
│   ├── coordinator.py    # Training coordinator server
│   ├── volunteer.py      # Volunteer compute client
│   ├── prepare_data.py   # Data preparation
│   ├── sample.py         # Text generation from checkpoint
│   └── test_integration.py
├── requirements.txt
└── README.md
```

## Credits

Model architecture adapted from [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) (MIT License).
