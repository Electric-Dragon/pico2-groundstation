import numpy as np
import pytest

from polytope3d.algos.kdop import AXES_7, make_directions
from polytope3d.polytope import Polytope
from polytope3d.wire import PacketError, decode_packet, encode_packet


def _sample_aabb():
    A = np.vstack([np.eye(3), -np.eye(3)])
    b = np.array([1.23456789, 2.0, 3.5, -0.1, -0.2, -1.5])
    return Polytope(A, b, method="aabb", obstacle_id=3, margin=0.05)


def _sample_kdop14():
    normals = make_directions(AXES_7)
    pts = np.array([[0.0, 0.0, 2.0], [0.5, 0.2, 2.4], [-0.3, 0.6, 2.8], [0.1, -0.4, 2.2]])
    b = (pts @ normals.T).max(axis=0)
    return Polytope(normals, b, method="kdop14", obstacle_id=4), pts


def _sample_obb():
    ang = 0.7
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    A = np.vstack([R.T, -R.T])
    pts = np.array([[1.0, 2.0, 3.0], [1.5, 2.2, 3.8], [0.8, 2.5, 3.1], [1.2, 1.9, 3.4]])
    b = (pts @ A.T).max(axis=0)
    return Polytope(A, b, method="obb", obstacle_id=5, part_id=1), pts


def test_round_trip_fixed_and_general_polytopes():
    aabb = _sample_aabb()
    kdop, kdop_pts = _sample_kdop14()
    obb, obb_pts = _sample_obb()

    raw = encode_packet([aabb, kdop, obb], frame_id=99, t_capture_us=123456789, too_close=True)
    # 20 hdr + (8+24) aabb + (8+56) kdop14 + (8+96) obb + 4 crc = 224 bytes
    assert len(raw) == 224

    pkt = decode_packet(raw)
    assert pkt.frame_id == 99
    assert pkt.t_capture_us == 123456789
    assert pkt.too_close is True
    assert len(pkt.polytopes) == 3

    p_aabb, p_kdop, p_obb = pkt.polytopes
    assert (
        p_aabb.method == "aabb" and p_aabb.obstacle_id == 3 and p_aabb.margin == pytest.approx(0.05)
    )
    assert np.all(p_aabb.b >= aabb.b)  # conservative upward rounding
    assert p_kdop.contains(kdop_pts, tol=0.0).all()
    assert p_obb.contains(obb_pts, tol=0.0).all()


def test_bit_flip_and_truncation_rejected():
    raw = bytearray(encode_packet([_sample_aabb()], frame_id=1))
    bad = bytearray(raw)
    bad[10] ^= 0x01
    with pytest.raises(PacketError, match="CRC32"):
        decode_packet(bad)
    with pytest.raises(PacketError, match="short"):
        decode_packet(raw[:10])


def test_max_bytes_limit_enforced():
    with pytest.raises(PacketError, match="max_bytes"):
        encode_packet([_sample_aabb()], max_bytes=30)
