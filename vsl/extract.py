import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from vsl.features import D, frame_vector

POSE_MODEL = "models/pose_landmarker_lite.task"
HAND_MODEL = "models/hand_landmarker.task"

LEFT_WRIST, RIGHT_WRIST = 15, 16   # chỉ số cổ tay trái/phải của người ký trong pose MediaPipe


def assign_hands(pose, hands):
    """Gán mỗi bàn tay cho tay trái/phải CỦA NGƯỜI KÝ theo khoảng cách tới cổ tay pose.

    pose: (33, 3) hoặc None; hands: list các mảng (21, 3), tối đa 2.
    Trả về (left, right), mỗi cái là mảng (21, 3) hoặc None.
    """
    if pose is None or not hands:
        return None, None

    def d(hand, k):
        # hand[0] là cổ tay của bàn tay; so với điểm pose số k, chỉ dùng (x, y)
        return float(np.linalg.norm(hand[0, :2] - pose[k, :2]))

    if len(hands) == 1:
        h = hands[0]
        return (h, None) if d(h, LEFT_WRIST) <= d(h, RIGHT_WRIST) else (None, h)

    h0, h1 = hands[0], hands[1]
    keep = d(h0, LEFT_WRIST) + d(h1, RIGHT_WRIST)   # h0 là trái, h1 là phải
    swap = d(h0, RIGHT_WRIST) + d(h1, LEFT_WRIST)   # h0 là phải, h1 là trái
    return (h0, h1) if keep <= swap else (h1, h0)

def open_landmarkers(pose_model=POSE_MODEL, hand_model=HAND_MODEL, hand_conf=0.5):
    """Tạo cặp (pose, hand) landmarker chế độ VIDEO. Dùng chung cho video file và webcam."""
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_model)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=hand_conf,
        min_hand_presence_confidence=hand_conf,
        min_tracking_confidence=hand_conf)
    return (vision.PoseLandmarker.create_from_options(pose_opts),
            vision.HandLandmarker.create_from_options(hand_opts))


def detect_frame(pl, hl, bgr, ts):
    """1 ảnh BGR -> (pose|None, left|None, right|None). ts: mili-giây, phải tăng dần."""
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    pr, hr = pl.detect_for_video(img, ts), hl.detect_for_video(img, ts)
    pose = None
    if pr.pose_landmarks:
        lm = pr.pose_landmarks[0]
        if min(lm[11].visibility, lm[12].visibility) >= 0.5:
            pose = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    hands = [np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32) for hand in hr.hand_landmarks]
    return (pose, *assign_hands(pose, hands))


def read_landmarks(path, pose_model=POSE_MODEL, hand_model=HAND_MODEL, hand_conf=0.5):
    """Đọc video -> (list mỗi frame: (pose|None, left|None, right|None), aspect)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    pl, hl = open_landmarkers(pose_model, hand_model, hand_conf)
    with pl, hl:   # landmarker mới cho mỗi video: chế độ VIDEO "nhớ" frame trước
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(detect_frame(pl, hl, bgr, int(i * 1000 / fps)))
            i += 1
    cap.release()
    return frames, (w / h if h else 1.0)

def extract_video(path, pose_model=POSE_MODEL, hand_model=HAND_MODEL, hand_conf=0.5):
    """Video -> (n, D): chỉ giữ frame có pose."""
    frames, aspect = read_landmarks(path, pose_model, hand_model, hand_conf)
    vecs = [v for v in (frame_vector(p, l, r, aspect) for p, l, r in frames) if v is not None]
    return np.stack(vecs) if vecs else np.zeros((0, D), dtype=np.float32)