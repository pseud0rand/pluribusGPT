"""
Integration tests for pluribusGPT volunteer computing.

Run with: python -m pytest nanogpt_volunteer/test_integration.py -v
"""
import asyncio
import os
import tempfile
import threading
import time

import numpy as np
import pytest
import torch

from .model import GPT, GPTConfig
from .protocol import (
    encode_message, decode_message, MsgType,
    serialize_state_dict, deserialize_state_dict,
    serialize_gradients, deserialize_gradients,
    serialize_batch, deserialize_batch,
)


# ── Unit tests ────────────────────────────────────────────────────────────────

def test_protocol_roundtrip():
    metadata = {'batch_id': 42, 'iter_num': 100, 'device': 'cpu'}
    payload = b'\x00\x01\x02\x03' * 16
    encoded = encode_message(MsgType.BATCH, metadata, payload)
    msg_type, meta_out, payload_out = decode_message(encoded)
    assert msg_type == MsgType.BATCH
    assert meta_out == metadata
    assert payload_out == payload


def test_state_dict_serialization():
    config = GPTConfig(block_size=64, vocab_size=65, n_layer=2, n_head=2, n_embd=64)
    model = GPT(config)
    original = model.state_dict()
    data = serialize_state_dict(original)
    assert isinstance(data, bytes)
    loaded = deserialize_state_dict(data)
    for k in original:
        assert torch.allclose(original[k].float(), loaded[k].float()), f"Mismatch: {k}"


def test_gradient_serialization():
    config = GPTConfig(block_size=64, vocab_size=65, n_layer=2, n_head=2, n_embd=64)
    model = GPT(config)
    x = torch.randint(0, 65, (2, 32))
    y = torch.randint(0, 65, (2, 32))
    model.zero_grad()
    _, loss = model(x, y)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    data = serialize_gradients(grads)
    loaded = deserialize_gradients(data)
    for k in grads:
        assert torch.allclose(grads[k], loaded[k]), f"Gradient mismatch: {k}"


def test_batch_serialization():
    x = torch.randint(0, 65, (4, 32))
    y = torch.randint(0, 65, (4, 32))
    data = serialize_batch(x, y)
    x2, y2 = deserialize_batch(data)
    assert torch.equal(x, x2)
    assert torch.equal(y, y2)


# ── End-to-end test ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_end_to_end_training():
    """
    Runs a coordinator + volunteer loop for 10 iterations and verifies
    that training loss decreases.
    """
    import pickle
    from pathlib import Path
    from .coordinator import Coordinator
    from .volunteer import Volunteer

    # Create temporary data directory with tiny dataset
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / 'data'
        data_dir.mkdir()
        out_dir = Path(tmpdir) / 'out'
        out_dir.mkdir()

        # Generate tiny dataset (65-char vocabulary, Shakespeare-style)
        vocab_size = 65
        n_tokens = 10000
        rng = np.random.default_rng(42)
        tokens = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
        n_train = int(n_tokens * 0.9)
        tokens[:n_train].tofile(str(data_dir / 'train.bin'))
        tokens[n_train:].tofile(str(data_dir / 'val.bin'))
        with open(data_dir / 'meta.pkl', 'wb') as f:
            pickle.dump({'vocab_size': vocab_size}, f)

        # Build coordinator args
        import argparse
        coord_args = argparse.Namespace(
            host='127.0.0.1', port=19876,
            data_dir=str(data_dir), out_dir=str(out_dir),
            block_size=32, n_layer=2, n_head=2, n_embd=64,
            dropout=0.0, bias=False, init_from_scratch=True,
            batch_size=4, max_iters=10,
            eval_interval=5, eval_iters=5,
            learning_rate=1e-3, weight_decay=1e-1,
            beta1=0.9, beta2=0.99, grad_clip=1.0,
            warmup_iters=2, lr_decay_iters=10, min_lr=1e-4,
            min_volunteer_responses=1, volunteer_timeout=30.0,
            weight_broadcast_interval=5,
            device='cpu',
        )
        vol_args = argparse.Namespace(
            host='127.0.0.1', port=19876, device='cpu',
        )

        coordinator = Coordinator(coord_args)
        volunteer = Volunteer(vol_args)

        # Capture loss values
        losses_logged = []
        orig_estimate = coordinator.estimate_loss

        def patched_estimate():
            result = orig_estimate()
            losses_logged.append(result['val'])
            return result

        coordinator.estimate_loss = patched_estimate

        async def run_all():
            await asyncio.gather(
                coordinator.run(),
                volunteer.run(),
            )

        await asyncio.wait_for(run_all(), timeout=120)

        assert len(losses_logged) >= 2, "Expected at least 2 loss evaluations"
        first_loss = losses_logged[0]
        last_loss = losses_logged[-1]
        print(f"Loss: {first_loss:.4f} → {last_loss:.4f}")
        assert last_loss < first_loss, (
            f"Expected loss to decrease, got {first_loss:.4f} → {last_loss:.4f}"
        )
