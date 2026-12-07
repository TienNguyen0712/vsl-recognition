import numpy as np
from vsl.extract import assign_hands

def pose_with_wrists(lw, rw):
    p = np.zeros((33, 3), dtype=np.float32)
    p[15, :2], p[16, :2] = lw, rw          # 15 = cổ tay trái, 16 = cổ tay phải
    return p

def hand_at(x, y):
    h = np.zeros((21, 3), dtype=np.float32)
    h[0, :2] = (x, y)                       # điểm 0 của bàn tay = cổ tay
    return h

POSE = pose_with_wrists(lw=(0.7, 0.5), rw=(0.3, 0.5))

def test_no_hands():
    assert assign_hands(POSE, []) == (None, None)

def test_one_hand_goes_to_nearest_wrist():
    left, right = assign_hands(POSE, [hand_at(0.68, 0.52)])
    assert left is not None and right is None

def test_two_hands_order_does_not_matter():
    a, b = hand_at(0.31, 0.5), hand_at(0.69, 0.5)
    for hands in ([a, b], [b, a]):
        left, right = assign_hands(POSE, hands)
        assert left[0, 0] == np.float32(0.69) and right[0, 0] == np.float32(0.31)