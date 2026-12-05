import numpy as np

POSE_IDX = (0, 11, 12, 13, 14, 15, 16)   # mũi, 2 vai, 2 khuỷu, 2 cổ tay
D = 2 * 21 * 3 + 2 * len(POSE_IDX) + 2   # 142


def frame_vector(pose, left, right, aspect: float = 1.0):
    """Keypoint MediaPipe của 1 frame -> vector (D,) float32, hoặc None nếu không chuẩn hóa được.

    pose: (33, 3); left/right: (21, 3) hoặc None. Tọa độ [0, 1] theo khung ảnh.
    aspect = width / height của khung ảnh gốc (224x224 -> 1.0, webcam 640x480 -> 4/3).
    """
    if pose is None:
        return None
    pose = np.asarray(pose, dtype=np.float32).copy()
    pose[:, 0] *= aspect                      # đưa x về cùng đơn vị với y khi khung không vuông

    center = (pose[11, :2] + pose[12, :2]) / 2
    scale = np.linalg.norm(pose[11, :2] - pose[12, :2])
    if scale < 1e-6:
        return None                           # hai vai trùng nhau: không chia được

    def hand_block(hand):
        if hand is None:
            return np.zeros(63, dtype=np.float32), 0.0
        h = np.asarray(hand, dtype=np.float32).copy()
        h[:, 0] *= aspect
        h[:, 2] *= aspect                     # z của tay MediaPipe dùng cùng thang với x
        h[:, :2] = (h[:, :2] - center) / scale
        h[:, 2] = (h[:, 2] - h[0, 2]) / scale  # z tương đối so với cổ tay
        return h.ravel(), 1.0

    l, fl = hand_block(left)
    r, fr = hand_block(right)
    p = ((pose[list(POSE_IDX), :2] - center) / scale).ravel()
    return np.concatenate([l, r, p, [fl, fr]]).astype(np.float32)


def resample(seq, T: int = 30):
    """(n, D) -> (T, D) bằng nội suy tuyến tính theo thời gian; giữ nguyên frame đầu và cuối."""
    seq = np.asarray(seq, dtype=np.float32)
    n = len(seq)
    if n == 0:
        raise ValueError("chuỗi rỗng: không có frame nào có pose")
    if n == 1:
        return np.repeat(seq, T, axis=0)
    pos = np.linspace(0, n - 1, T)            # T vị trí đều nhau trên thang 0..n-1
    idx = np.arange(n)
    return np.stack([np.interp(pos, idx, seq[:, j]) for j in range(seq.shape[1])],
                    axis=1).astype(np.float32)