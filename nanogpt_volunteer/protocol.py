"""
Wire protocol for coordinator–volunteer communication.

Message format (over TCP):
  [4 bytes big-endian total length]
  [1 byte msg_type]
  [4 bytes big-endian metadata length]
  [4 bytes big-endian tensor payload length]
  [metadata bytes (msgpack)]
  [tensor payload bytes (zlib-compressed torch state dict or gradient bytes)]
"""
import io
import struct
import zlib
from enum import IntEnum

import msgpack
import torch


class MsgType(IntEnum):
    # Coordinator → Volunteer
    WELCOME = 1       # initial model weights + config
    BATCH = 2         # training batch (token ids)
    WEIGHT_UPDATE = 3 # updated model weights after aggregation
    HEARTBEAT_PING = 4
    SHUTDOWN = 5
    # Volunteer → Coordinator
    REGISTER = 10     # volunteer announces capabilities
    GRADIENTS = 11    # computed gradients for a batch
    HEARTBEAT_PONG = 12
    STATUS = 13       # optional status/metrics report


HEADER_FMT = '>BII'  # msg_type (1B), meta_len (4B), payload_len (4B)
HEADER_SIZE = struct.calcsize(HEADER_FMT)
LENGTH_PREFIX_SIZE = 4


def encode_message(msg_type: MsgType, metadata: dict, tensor_payload: bytes = b'') -> bytes:
    meta_bytes = msgpack.packb(metadata, use_bin_type=True)
    header = struct.pack(HEADER_FMT, int(msg_type), len(meta_bytes), len(tensor_payload))
    return header + meta_bytes + tensor_payload


def decode_message(data: bytes):
    msg_type_int, meta_len, payload_len = struct.unpack_from(HEADER_FMT, data, 0)
    offset = HEADER_SIZE
    meta_bytes = data[offset:offset + meta_len]
    offset += meta_len
    tensor_payload = data[offset:offset + payload_len]
    metadata = msgpack.unpackb(meta_bytes, raw=False)
    return MsgType(msg_type_int), metadata, tensor_payload


async def send_msg(writer, msg_type: MsgType, metadata: dict, tensor_payload: bytes = b''):
    payload = encode_message(msg_type, metadata, tensor_payload)
    length_prefix = struct.pack('>I', len(payload))
    writer.write(length_prefix + payload)
    await writer.drain()


async def recv_msg(reader):
    length_data = await reader.readexactly(LENGTH_PREFIX_SIZE)
    total_len = struct.unpack('>I', length_data)[0]
    data = await reader.readexactly(total_len)
    return decode_message(data)


def serialize_state_dict(state_dict: dict) -> bytes:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return zlib.compress(buf.getvalue(), level=1)


def deserialize_state_dict(data: bytes) -> dict:
    buf = io.BytesIO(zlib.decompress(data))
    return torch.load(buf, map_location='cpu', weights_only=True)


def serialize_gradients(grad_dict: dict) -> bytes:
    """Serialize {param_name: gradient_tensor} to compressed bytes."""
    cpu_grads = {k: v.cpu() for k, v in grad_dict.items()}
    buf = io.BytesIO()
    torch.save(cpu_grads, buf)
    return zlib.compress(buf.getvalue(), level=1)


def deserialize_gradients(data: bytes) -> dict:
    buf = io.BytesIO(zlib.decompress(data))
    return torch.load(buf, map_location='cpu', weights_only=True)


def serialize_batch(x: torch.Tensor, y: torch.Tensor) -> bytes:
    buf = io.BytesIO()
    torch.save({'x': x.cpu(), 'y': y.cpu()}, buf)
    return zlib.compress(buf.getvalue(), level=1)


def deserialize_batch(data: bytes):
    buf = io.BytesIO(zlib.decompress(data))
    d = torch.load(buf, map_location='cpu', weights_only=True)
    return d['x'], d['y']
