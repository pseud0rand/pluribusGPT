"""
Volunteer: connects to the coordinator, receives training batches, computes
gradients locally, and returns them. Reconnects automatically on disconnection.

Usage:
  python -m nanogpt_volunteer volunteer --host <coordinator_ip> [options]
"""
import argparse
import asyncio
import logging
import time

import torch

from .model import GPT, GPTConfig
from .protocol import (
    MsgType, send_msg, recv_msg,
    deserialize_state_dict, serialize_gradients, deserialize_batch,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [volunteer] %(message)s')
log = logging.getLogger(__name__)

READ_TIMEOUT = 120
PONG_TIMEOUT = 30


class Volunteer:

    def __init__(self, args):
        self.args = args
        self.host = args.host
        self.port = args.port
        self.device = args.device
        self.model: GPT | None = None

    def _init_model(self, config_dict: dict):
        config = GPTConfig(**config_dict)
        self.model = GPT(config)
        self.model.to(self.device)
        self.model.train()
        log.info(
            f"Model initialized: {self.model.get_num_params()/1e6:.2f}M params"
        )

    def _update_weights(self, state_dict: dict):
        self.model.load_state_dict(state_dict)

    @torch.enable_grad()
    def _compute_gradients(self, x: torch.Tensor, y: torch.Tensor) -> dict:
        self.model.zero_grad()
        x = x.to(self.device)
        y = y.to(self.device)
        _, loss = self.model(x, y)
        loss.backward()
        grads = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.detach().cpu().clone()
        return grads

    async def _connect_with_retry(self):
        delay = 1.0
        while True:
            try:
                log.info(f"Connecting to {self.host}:{self.port}...")
                reader, writer = await asyncio.open_connection(self.host, self.port)
                log.info("Connected.")
                return reader, writer
            except (ConnectionRefusedError, OSError) as e:
                log.warning(f"Connection failed: {e}. Retrying in {delay:.0f}s...")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60.0)

    async def _session(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        # Register
        await send_msg(writer, MsgType.REGISTER, {
            'device': self.device,
            'torch_version': torch.__version__,
        })

        # Wait for WELCOME
        msg_type, metadata, payload = await asyncio.wait_for(
            recv_msg(reader), timeout=60
        )
        if msg_type != MsgType.WELCOME:
            raise RuntimeError(f"Expected WELCOME, got {msg_type}")

        config_dict = metadata['config']
        state_dict = deserialize_state_dict(payload)
        self._init_model(config_dict)
        self._update_weights(state_dict)
        log.info(f"Received model at iter {metadata.get('iter_num', 0)}")

        while True:
            msg_type, metadata, payload = await asyncio.wait_for(
                recv_msg(reader), timeout=READ_TIMEOUT
            )

            if msg_type == MsgType.HEARTBEAT_PING:
                await send_msg(writer, MsgType.HEARTBEAT_PONG, {})
                continue

            if msg_type == MsgType.WEIGHT_UPDATE:
                state_dict = deserialize_state_dict(payload)
                self._update_weights(state_dict)
                log.info(f"Weights updated at iter {metadata.get('iter_num', 0)}")
                continue

            if msg_type == MsgType.BATCH:
                batch_id = metadata.get('batch_id', -1)
                t0 = time.monotonic()
                x, y = deserialize_batch(payload)
                grads = self._compute_gradients(x, y)
                dt = time.monotonic() - t0
                log.info(f"Batch {batch_id}: gradients computed in {dt:.2f}s")
                grad_bytes = serialize_gradients(grads)
                await send_msg(writer, MsgType.GRADIENTS, {
                    'batch_id': batch_id,
                    'compute_time': dt,
                }, grad_bytes)
                continue

            if msg_type == MsgType.SHUTDOWN:
                log.info("Received SHUTDOWN from coordinator. Exiting.")
                return False  # don't reconnect

            log.warning(f"Unexpected message: {msg_type}")

    async def run(self):
        while True:
            reader, writer = await self._connect_with_retry()
            try:
                should_reconnect = await self._session(reader, writer)
                if should_reconnect is False:
                    break
            except asyncio.IncompleteReadError:
                log.warning("Connection closed by coordinator. Reconnecting...")
            except asyncio.TimeoutError:
                log.warning("Read timeout. Reconnecting...")
            except Exception as e:
                log.exception(f"Session error: {e}. Reconnecting...")
            finally:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass
            await asyncio.sleep(2)


def main():
    parser = argparse.ArgumentParser(description='pluribusGPT volunteer')
    parser.add_argument('--host', required=True, help='Coordinator hostname or IP')
    parser.add_argument('--port', type=int, default=9876)
    parser.add_argument(
        '--device',
        default='cuda' if torch.cuda.is_available() else 'cpu',
    )
    args = parser.parse_args()

    volunteer = Volunteer(args)
    asyncio.run(volunteer.run())


if __name__ == '__main__':
    main()
