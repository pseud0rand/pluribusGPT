"""
Coordinator: holds the authoritative model state, distributes batches to volunteers,
aggregates returned gradients, and steps the optimizer.

Usage:
  python -m nanogpt_volunteer coordinator [options]
"""
import argparse
import asyncio
import logging
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, GPTConfig
from .protocol import (
    MsgType, send_msg, recv_msg,
    serialize_state_dict, deserialize_gradients, serialize_batch,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [coordinator] %(message)s')
log = logging.getLogger(__name__)

HEARTBEAT_INTERVAL = 30
READ_TIMEOUT = 120


class Coordinator:

    def __init__(self, args):
        self.args = args
        self.host = args.host
        self.port = args.port
        self.device = args.device
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.iter_num = 0
        self.best_val_loss = float('inf')
        self.volunteers: dict[str, asyncio.StreamWriter] = {}
        self._volunteer_lock = asyncio.Lock()
        self._gradient_queue: asyncio.Queue = asyncio.Queue()

        self._init_data()
        self._init_model()

    def _init_data(self):
        data_dir = Path(self.args.data_dir)
        train_path = data_dir / 'train.bin'
        val_path = data_dir / 'val.bin'
        if not train_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {train_path}. "
                "Run: python -m nanogpt_volunteer prepare"
            )
        self.train_data = np.memmap(str(train_path), dtype=np.uint16, mode='r')
        self.val_data = np.memmap(str(val_path), dtype=np.uint16, mode='r')

        meta_path = data_dir / 'meta.pkl'
        if meta_path.exists():
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
            self.vocab_size = meta['vocab_size']
            log.info(f"Loaded vocab_size={self.vocab_size} from meta.pkl")
        else:
            self.vocab_size = 50304
            log.info(f"No meta.pkl found, using vocab_size={self.vocab_size}")

    def _init_model(self):
        args = self.args
        config = GPTConfig(
            block_size=args.block_size,
            vocab_size=self.vocab_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
            bias=args.bias,
        )
        ckpt_path = self.out_dir / 'ckpt.pt'
        if ckpt_path.exists() and not args.init_from_scratch:
            log.info(f"Resuming from checkpoint {ckpt_path}")
            checkpoint = torch.load(str(ckpt_path), map_location=self.device)
            config = GPTConfig(**checkpoint['model_args'])
            self.model = GPT(config)
            state_dict = checkpoint['model']
            unwanted = '_orig_mod.'
            state_dict = {k[len(unwanted):] if k.startswith(unwanted) else k: v
                          for k, v in state_dict.items()}
            self.model.load_state_dict(state_dict)
            self.iter_num = checkpoint.get('iter_num', 0)
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        else:
            log.info("Initializing fresh model")
            self.model = GPT(config)

        self.model.to(self.device)
        log.info(f"Model: {self.model.get_num_params()/1e6:.2f}M parameters")

        self.optimizer = self.model.configure_optimizers(
            weight_decay=args.weight_decay,
            learning_rate=args.learning_rate,
            betas=(args.beta1, args.beta2),
            device_type='cuda' if 'cuda' in self.device else 'cpu',
        )

    def get_batch(self, split: str):
        data = self.train_data if split == 'train' else self.val_data
        args = self.args
        ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        return x.to(self.device), y.to(self.device)

    def get_lr(self, it: int) -> float:
        args = self.args
        if it < args.warmup_iters:
            return args.learning_rate * it / args.warmup_iters
        if it > args.lr_decay_iters:
            return args.min_lr
        decay_ratio = (it - args.warmup_iters) / (args.lr_decay_iters - args.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return args.min_lr + coeff * (args.learning_rate - args.min_lr)

    @torch.no_grad()
    def estimate_loss(self):
        self.model.eval()
        losses = {}
        for split in ('train', 'val'):
            split_losses = []
            for _ in range(self.args.eval_iters):
                x, y = self.get_batch(split)
                _, loss = self.model(x, y)
                split_losses.append(loss.item())
            losses[split] = sum(split_losses) / len(split_losses)
        self.model.train()
        return losses

    def save_checkpoint(self):
        checkpoint = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'model_args': {
                'block_size': self.model.config.block_size,
                'vocab_size': self.model.config.vocab_size,
                'n_layer': self.model.config.n_layer,
                'n_head': self.model.config.n_head,
                'n_embd': self.model.config.n_embd,
                'dropout': self.model.config.dropout,
                'bias': self.model.config.bias,
            },
            'iter_num': self.iter_num,
            'best_val_loss': self.best_val_loss,
        }
        path = self.out_dir / 'ckpt.pt'
        torch.save(checkpoint, str(path))
        log.info(f"Checkpoint saved to {path}")

    def _validate_gradients(self, grad_dict: dict) -> bool:
        for name, grad in grad_dict.items():
            if not torch.isfinite(grad).all():
                log.warning(f"Non-finite gradients in {name}, discarding")
                return False
        return True

    def _aggregate_gradients(self, all_grads: list[dict]):
        """Average gradients across volunteers."""
        agg = {}
        for name in all_grads[0]:
            stacked = torch.stack([g[name].float() for g in all_grads])
            agg[name] = stacked.mean(dim=0)
        return agg

    async def _handle_volunteer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        peer = writer.get_extra_info('peername')
        vol_id = f"{peer[0]}:{peer[1]}"
        log.info(f"Volunteer connected: {vol_id}")

        try:
            # Wait for REGISTER
            msg_type, metadata, _ = await asyncio.wait_for(recv_msg(reader), timeout=30)
            if msg_type != MsgType.REGISTER:
                log.warning(f"{vol_id}: expected REGISTER, got {msg_type}")
                return

            device_info = metadata.get('device', 'unknown')
            log.info(f"{vol_id}: registered, device={device_info}")

            # Send WELCOME with current model state
            model_bytes = serialize_state_dict(self.model.state_dict())
            await send_msg(writer, MsgType.WELCOME, {
                'iter_num': self.iter_num,
                'config': {
                    'block_size': self.model.config.block_size,
                    'vocab_size': self.model.config.vocab_size,
                    'n_layer': self.model.config.n_layer,
                    'n_head': self.model.config.n_head,
                    'n_embd': self.model.config.n_embd,
                    'dropout': self.model.config.dropout,
                    'bias': self.model.config.bias,
                },
            }, model_bytes)

            async with self._volunteer_lock:
                self.volunteers[vol_id] = writer

            try:
                while True:
                    msg_type, metadata, payload = await asyncio.wait_for(
                        recv_msg(reader), timeout=READ_TIMEOUT
                    )

                    if msg_type == MsgType.HEARTBEAT_PONG:
                        continue

                    if msg_type == MsgType.GRADIENTS:
                        batch_id = metadata.get('batch_id', -1)
                        grads = deserialize_gradients(payload)
                        if self._validate_gradients(grads):
                            await self._gradient_queue.put((vol_id, batch_id, grads))
                        continue

                    if msg_type == MsgType.STATUS:
                        log.info(f"{vol_id} status: {metadata}")
                        continue

                    log.warning(f"{vol_id}: unexpected message {msg_type}")

            finally:
                async with self._volunteer_lock:
                    self.volunteers.pop(vol_id, None)
                log.info(f"Volunteer disconnected: {vol_id}")

        except asyncio.IncompleteReadError:
            log.info(f"{vol_id}: connection closed")
        except asyncio.TimeoutError:
            log.warning(f"{vol_id}: timed out")
        except Exception as e:
            log.exception(f"{vol_id}: error: {e}")
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _distribute_batch(self, x: torch.Tensor, y: torch.Tensor, batch_id: int):
        batch_bytes = serialize_batch(x, y)
        async with self._volunteer_lock:
            targets = list(self.volunteers.values())

        if not targets:
            return

        metadata = {'batch_id': batch_id, 'iter_num': self.iter_num}
        sends = [send_msg(w, MsgType.BATCH, metadata, batch_bytes) for w in targets]
        results = await asyncio.gather(*sends, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                log.warning(f"Failed to send batch to a volunteer: {r}")

    async def _broadcast_weights(self):
        model_bytes = serialize_state_dict(self.model.state_dict())
        metadata = {'iter_num': self.iter_num}
        async with self._volunteer_lock:
            targets = list(self.volunteers.values())
        sends = [send_msg(w, MsgType.WEIGHT_UPDATE, metadata, model_bytes) for w in targets]
        await asyncio.gather(*sends, return_exceptions=True)

    async def _send_heartbeats(self):
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL)
            async with self._volunteer_lock:
                targets = list(self.volunteers.values())
            pings = [send_msg(w, MsgType.HEARTBEAT_PING, {}) for w in targets]
            await asyncio.gather(*pings, return_exceptions=True)

    async def _training_loop(self):
        args = self.args
        log.info("Training loop started. Waiting for volunteers...")

        while True:
            async with self._volunteer_lock:
                n_vols = len(self.volunteers)
            if n_vols > 0:
                break
            await asyncio.sleep(2)

        log.info(f"Starting training with {n_vols} volunteer(s)")

        while self.iter_num < args.max_iters:
            # Evaluation
            if self.iter_num % args.eval_interval == 0:
                losses = self.estimate_loss()
                log.info(
                    f"iter {self.iter_num}: train loss={losses['train']:.4f}, "
                    f"val loss={losses['val']:.4f}"
                )
                if losses['val'] < self.best_val_loss:
                    self.best_val_loss = losses['val']
                    self.save_checkpoint()

            # Set learning rate
            lr = self.get_lr(self.iter_num)
            for pg in self.optimizer.param_groups:
                pg['lr'] = lr

            # Distribute batch
            x, y = self.get_batch('train')
            await self._distribute_batch(x, y, self.iter_num)

            # Collect gradients
            deadline = time.monotonic() + args.volunteer_timeout
            collected = []
            while (
                len(collected) < args.min_volunteer_responses
                and time.monotonic() < deadline
            ):
                try:
                    remaining = deadline - time.monotonic()
                    _, _, grads = await asyncio.wait_for(
                        self._gradient_queue.get(), timeout=max(remaining, 0.1)
                    )
                    collected.append(grads)
                except asyncio.TimeoutError:
                    break

            if not collected:
                log.warning(f"iter {self.iter_num}: no gradients received, skipping")
                continue

            # Aggregate and apply
            agg_grads = self._aggregate_gradients(collected)
            self.optimizer.zero_grad()
            for name, param in self.model.named_parameters():
                if name in agg_grads and param.requires_grad:
                    param.grad = agg_grads[name].to(self.device)

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), args.grad_clip)
            self.optimizer.step()

            log.info(
                f"iter {self.iter_num}: lr={lr:.6f}, "
                f"gradients from {len(collected)} volunteer(s)"
            )

            self.iter_num += 1

            # Broadcast updated weights periodically
            if self.iter_num % args.weight_broadcast_interval == 0:
                await self._broadcast_weights()

        # Final checkpoint
        self.save_checkpoint()
        log.info("Training complete.")

        # Notify volunteers to shut down
        async with self._volunteer_lock:
            targets = list(self.volunteers.values())
        await asyncio.gather(
            *[send_msg(w, MsgType.SHUTDOWN, {}) for w in targets],
            return_exceptions=True,
        )

    async def run(self):
        server = await asyncio.start_server(
            self._handle_volunteer, self.host, self.port
        )
        log.info(f"Coordinator listening on {self.host}:{self.port}")

        async with server:
            await asyncio.gather(
                server.serve_forever(),
                self._training_loop(),
                self._send_heartbeats(),
            )


def main():
    parser = argparse.ArgumentParser(description='pluribusGPT coordinator')
    # Network
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=9876)
    # Data
    parser.add_argument('--data_dir', default='data/shakespeare_char')
    parser.add_argument('--out_dir', default='out-volunteer')
    # Model
    parser.add_argument('--block_size', type=int, default=256)
    parser.add_argument('--n_layer', type=int, default=6)
    parser.add_argument('--n_head', type=int, default=6)
    parser.add_argument('--n_embd', type=int, default=384)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--bias', action='store_true', default=False)
    parser.add_argument('--init_from_scratch', action='store_true', default=False)
    # Training
    parser.add_argument('--batch_size', type=int, default=12)
    parser.add_argument('--max_iters', type=int, default=5000)
    parser.add_argument('--eval_interval', type=int, default=250)
    parser.add_argument('--eval_iters', type=int, default=200)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-1)
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.99)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--warmup_iters', type=int, default=100)
    parser.add_argument('--lr_decay_iters', type=int, default=5000)
    parser.add_argument('--min_lr', type=float, default=1e-4)
    # Volunteer
    parser.add_argument('--min_volunteer_responses', type=int, default=1)
    parser.add_argument('--volunteer_timeout', type=float, default=120.0)
    parser.add_argument('--weight_broadcast_interval', type=int, default=10)
    # Device
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    coordinator = Coordinator(args)
    asyncio.run(coordinator.run())


if __name__ == '__main__':
    main()
