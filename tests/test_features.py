import numpy as np
import pytest
from vsl.features import frame_vector, resample, D, POSE_IDX

def make_pose(cx=0.5, cy=0.4, half=0.1):
    pose = np.zeros((33, 3), dtype=np.float32)
    pose[:, 0], pose[:, 1] = cx, cy + 0.2
    pose[11, :2] = (cx + half, cy)
    pose[12, :2] = (cx - half, cy)
    return pose

def make_hand(seed):
    return np.random.default_rng(seed).uniform(0.3, 0.7, (21, 3)).astype(np.float32)

def test_layout():
    assert D == 142 and POSE_IDX == (0, 11, 12, 13, 14, 15, 16)
    v = frame_vector(make_pose(), make_hand(1), make_hand(2))
    assert v.shape == (D,) and v.dtype == np.float32

def test_normalized_shoulders():
    v = frame_vector(make_pose(), None, None)
    i11, i12 = 126 + 2 * POSE_IDX.index(11), 126 + 2 * POSE_IDX.index(12)
    np.testing.assert_allclose(v[i11:i11 + 2], [0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(v[i12:i12 + 2], [-0.5, 0.0], atol=1e-6)

def test_translation_and_scale_invariant():
    pose, l, r = make_pose(), make_hand(1), make_hand(2)
    s, t = 1.7, np.array([0.05, -0.08], dtype=np.float32)
    def move(a):
        b = a.copy(); b[:, :2] = a[:, :2] * s + t; b[:, 2] = a[:, 2] * s
        return b
    np.testing.assert_allclose(frame_vector(pose, l, r),
                               frame_vector(move(pose), move(l), move(r)), atol=1e-5)

def test_aspect_ratio_640x480():
    # cùng tọa độ pixel: chuẩn hóa theo khung 4:3 với aspect, hoặc theo đơn vị vuông
    rng = np.random.default_rng(3)
    px_pose, px_l = make_pose() * 480, rng.uniform(150, 450, (21, 3)).astype(np.float32)
    a = frame_vector(px_pose / [640, 480, 640], px_l / [640, 480, 640], None, aspect=640 / 480)
    b = frame_vector(px_pose / 480, px_l / 480, None, aspect=1.0)
    np.testing.assert_allclose(a, b, atol=1e-5)

def test_missing_hand_zero_and_flag():
    v = frame_vector(make_pose(), None, make_hand(2))
    assert np.all(v[:63] == 0) and v[140] == 0 and v[141] == 1

def test_no_pose_returns_none():
    assert frame_vector(None, make_hand(1), make_hand(2)) is None

def test_resample_75_to_30_keeps_ends():
    seq = np.random.default_rng(0).normal(size=(75, D)).astype(np.float32)
    out = resample(seq)
    assert out.shape == (30, D)
    np.testing.assert_allclose(out[0], seq[0]); np.testing.assert_allclose(out[-1], seq[-1], atol=1e-6)

def test_resample_single_frame_and_empty():
    one = np.ones((1, D), dtype=np.float32)
    assert resample(one).shape == (30, D)
    with pytest.raises(ValueError):
        resample(np.zeros((0, D), dtype=np.float32))