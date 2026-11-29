"""Versioned little-endian binary wire packet for obstacle polytopes with CRC32 checksum.

Designed for sending compact obstacle polytopes from the ground station to a microcontroller
(e.g. Raspberry Pi Pico 2 W) or C/C++ planner:
  - Fixed-direction methods (aabb, kdop14, kdop26) omit known normals and send only float32 `b`
    (4 bytes/plane: 24 B for AABB, 56 B for 14-DOP, 104 B for 26-DOP).
  - General methods (obb, hull, hull_simple, split_obb) send float32 (ax, ay, az, b)
    (16 bytes/plane).
  - Offsets `b` are conservatively rounded upward to float32 so quantization never shrinks
    a polytope or drops a contained point.
"""

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from polytope3d.algos.kdop import AXES_7, AXES_13, make_directions
from polytope3d.polytope import Polytope

MAGIC = 0x5033  # "P3"
VERSION = 1
FLAG_TOO_CLOSE = 0x01

_HEADER = struct.Struct("<HBBIQHH")  # 20 bytes: magic, ver, flags, frame_id, t_us, n_poly, res
_POLY_HDR = struct.Struct("<HBBHH")  # 8 bytes: obstacle_id, part_id, method_id, n_planes, margin_mm
_CRC = struct.Struct("<I")  # 4 bytes: CRC32

METHOD_TO_ID = {
    "custom": 0,
    "aabb": 1,
    "obb": 2,
    "kdop14": 3,
    "kdop26": 4,
    "hull": 5,
    "hull_simple": 6,
    "split_obb": 7,
    "vhacd": 8,
}
ID_TO_METHOD = {v: k for k, v in METHOD_TO_ID.items()}

_AABB_NORMALS = np.vstack([np.eye(3), -np.eye(3)]).astype(np.float64)
FIXED_NORMALS = {
    "aabb": _AABB_NORMALS,
    "kdop14": make_directions(AXES_7),
    "kdop26": make_directions(AXES_13),
}


class PacketError(ValueError):
    """Raised when a wire packet is corrupted, truncated, oversized, or unsupported."""


@dataclass(frozen=True)
class PolytopePacket:
    frame_id: int
    t_capture_us: int
    polytopes: tuple[Polytope, ...]
    too_close: bool = False
    version: int = VERSION


def _round_up_f32(values: np.ndarray, extra_slack: float = 0.0) -> np.ndarray:
    """Convert float64 offsets to float32, guaranteeing result >= values + extra_slack."""
    target = np.asarray(values, dtype=np.float64) + extra_slack
    f32 = target.astype(np.float32)
    need_bump = f32.astype(np.float64) < target
    return np.where(need_bump, np.nextafter(f32, np.float32(np.inf)), f32)


def encode_packet(
    polytopes,
    *,
    frame_id: int = 0,
    t_capture_us: int = 0,
    too_close: bool = False,
    max_bytes: int | None = None,
) -> bytes:
    """Pack a frame's polytopes into a versioned little-endian binary packet with CRC32."""
    polys = list(polytopes)
    if len(polys) > 0xFFFF:
        raise PacketError(f"too many polytopes for uint16 count: {len(polys)}")

    flags = FLAG_TOO_CLOSE if too_close else 0
    chunks = [_HEADER.pack(MAGIC, VERSION, flags, int(frame_id), int(t_capture_us), len(polys), 0)]

    for p in polys:
        method_id = METHOD_TO_ID.get(p.method, 0)
        fixed = FIXED_NORMALS.get(p.method)
        use_fixed = (
            fixed is not None and p.A.shape == fixed.shape and np.allclose(p.A, fixed, atol=1e-6)
        )
        if not use_fixed and method_id in (1, 3, 4):
            method_id = 0  # fall back to general encoding if normals were customized

        margin_mm = int(np.clip(round(p.margin * 1000.0), 0, 0xFFFF))
        chunks.append(
            _POLY_HDR.pack(
                int(p.obstacle_id) & 0xFFFF,
                int(p.part_id) & 0xFF,
                method_id,
                p.n_planes,
                margin_mm,
            )
        )
        if use_fixed:
            b32 = _round_up_f32(p.b)
            chunks.append(b32.astype("<f4").tobytes())
        else:
            # Quantizing normals to float32 adds <= ~1e-7 * ||x||; 1e-5 m slack covers up to ~100 m.
            a32 = p.A.astype(np.float32)
            a32 = a32 / np.linalg.norm(a32, axis=1, keepdims=True)
            b32 = _round_up_f32(p.b, extra_slack=1e-5)
            planes = np.hstack([a32, b32[:, None]]).astype("<f4")
            chunks.append(planes.tobytes())

    body = b"".join(chunks)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    packet = body + _CRC.pack(crc)
    if max_bytes is not None and len(packet) > max_bytes:
        raise PacketError(f"packet size {len(packet)} bytes exceeds max_bytes={max_bytes}")
    return packet


def decode_packet(data: bytes | bytearray | memoryview) -> PolytopePacket:
    """Validate checksum and header, then unpack a binary polytope packet."""
    buf = memoryview(data)
    min_len = _HEADER.size + _CRC.size
    if len(buf) < min_len:
        raise PacketError(f"packet too short: {len(buf)} bytes (need at least {min_len})")

    body = buf[: -_CRC.size]
    (expected_crc,) = _CRC.unpack_from(buf, len(buf) - _CRC.size)
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise PacketError(f"CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}")

    magic, version, flags, frame_id, t_capture_us, n_poly, _ = _HEADER.unpack_from(body, 0)
    if magic != MAGIC:
        raise PacketError(f"bad magic: 0x{magic:04x} (expected 0x{MAGIC:04x})")
    if version != VERSION:
        raise PacketError(f"unsupported packet version: {version}")

    offset = _HEADER.size
    polytopes: list[Polytope] = []
    for _ in range(n_poly):
        if offset + _POLY_HDR.size > len(body):
            raise PacketError("truncated polytope header")
        obs_id, part_id, method_id, n_planes, margin_mm = _POLY_HDR.unpack_from(body, offset)
        offset += _POLY_HDR.size
        method = ID_TO_METHOD.get(method_id)
        if method is None:
            raise PacketError(f"unknown method_id: {method_id}")

        fixed = FIXED_NORMALS.get(method)
        if fixed is not None:
            if n_planes != len(fixed):
                raise PacketError(
                    f"fixed method {method} expects {len(fixed)} planes, got {n_planes}"
                )
            byte_len = n_planes * 4
            if offset + byte_len > len(body):
                raise PacketError("truncated fixed-direction offsets")
            b = np.frombuffer(body[offset : offset + byte_len], dtype="<f4").astype(np.float64)
            offset += byte_len
            A = fixed.copy()
        else:
            byte_len = n_planes * 16
            if offset + byte_len > len(body):
                raise PacketError("truncated plane data")
            raw = np.frombuffer(body[offset : offset + byte_len], dtype="<f4").reshape(n_planes, 4)
            offset += byte_len
            A = raw[:, :3].astype(np.float64)
            A = A / np.linalg.norm(A, axis=1, keepdims=True)
            b = raw[:, 3].astype(np.float64)

        polytopes.append(
            Polytope(
                A=A,
                b=b,
                method=method,
                obstacle_id=obs_id,
                margin=margin_mm / 1000.0,
                part_id=part_id,
            )
        )

    if offset != len(body):
        raise PacketError(f"trailing bytes in packet: {len(body) - offset}")

    return PolytopePacket(
        frame_id=frame_id,
        t_capture_us=t_capture_us,
        polytopes=tuple(polytopes),
        too_close=bool(flags & FLAG_TOO_CLOSE),
        version=version,
    )
