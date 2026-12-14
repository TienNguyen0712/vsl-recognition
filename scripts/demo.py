"""Demo webcam: bấm SPACE, ký 1 từ, màn hình hiện top-3.

Chạy từ thư mục gốc repo:
    python scripts/demo.py                    # webcam
    python scripts/demo.py --video <file.mp4> # đoán 1 video (kiểm tra / dự phòng khi webcam lỗi)
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsl.extract import HAND_MODEL, POSE_MODEL, detect_frame, open_landmarkers, read_landmarks  # noqa: E402
from vsl.features import frame_vector, resample  # noqa: E402
from vsl.models import GRUClassifier  # noqa: E402

FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)   # cv2.putText không viết được dấu tiếng Việt
ARMS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
WHITE, YELLOW, RED, ORANGE = (255, 255, 255), (255, 230, 0), (255, 70, 70), (255, 160, 0)


def load_model(path):
    ck = torch.load(path, map_location="cpu")
    model = GRUClassifier(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["labels"]


@torch.no_grad()
def predict(model, labels, frames, aspect):
    """frames: list (pose, left, right) -> top-3 [(nhãn, xác suất)], hoặc None nếu quá ít frame có pose."""
    vecs = [v for v in (frame_vector(p, l, r, aspect) for p, l, r in frames) if v is not None]
    if len(vecs) < 10:
        return None
    x = torch.tensor(resample(np.stack(vecs), 30)[None], dtype=torch.float32)
    prob = torch.softmax(model(x), dim=1)[0].numpy()
    return [(labels[k], float(prob[k])) for k in np.argsort(-prob)[:3]]


def draw_skeleton(bgr, pose, left, right):
    h, w = bgr.shape[:2]
    px = lambda p: (int(p[0] * w), int(p[1] * h))
    if pose is not None:
        for a, b in ARMS:
            cv2.line(bgr, px(pose[a]), px(pose[b]), (200, 200, 200), 2)
    for hand, color in ((left, (0, 0, 255)), (right, (255, 0, 0))):   # BGR: đỏ = tay trái, xanh = tay phải
        if hand is not None:
            for p in hand:
                cv2.circle(bgr, px(p), 3, color, -1)


def put_lines(bgr, lines):
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for i, (text, color) in enumerate(lines):
        d.text((15, 10 + 40 * i), text, font=FONT, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def result_lines(top, clip):
    if top is None:
        return [("Không thấy rõ hai vai, thử lại", RED)]
    lines = [(f"{i + 1}. {lab}   {p:.0%}", YELLOW if i == 0 else WHITE) for i, (lab, p) in enumerate(top)]
    if np.mean([l is not None or r is not None for _, l, r in clip]) < 0.5:
        lines.append(("(ít thấy tay, kết quả kém tin cậy)", ORANGE))
    return lines + [("SPACE: ký từ khác   Q: thoát", WHITE)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "results/gru.pt"))
    ap.add_argument("--seconds", type=float, default=3.0)   # bằng thời lượng clip của record.py
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--video")
    args = ap.parse_args()
    model, labels = load_model(args.model)
    pose_model, hand_model = ROOT / POSE_MODEL, ROOT / HAND_MODEL

    if args.video:
        frames, aspect = read_landmarks(args.video, pose_model, hand_model)
        print(predict(model, labels, frames, aspect))
        return

    cap = cv2.VideoCapture(args.cam)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    aspect = w / h if h else 1.0
    state, t0, clip, lines = "idle", 0.0, [], [("SPACE: ký 1 từ   Q: thoát", WHITE)]
    start, ts = time.monotonic(), -1
    pl, hl = open_landmarkers(pose_model, hand_model)
    with pl, hl:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            now = time.monotonic()
            ts = max(ts + 1, int((now - start) * 1000))   # chế độ VIDEO bắt buộc timestamp tăng dần
            pose, left, right = detect_frame(pl, hl, bgr, ts)

            if state == "count" and now - t0 >= 3:
                state, t0, clip = "rec", now, []
            if state == "rec":
                clip.append((pose, left, right))
                if now - t0 >= args.seconds:
                    state, lines = "idle", result_lines(predict(model, labels, clip, aspect), clip)

            draw_skeleton(bgr, pose, left, right)
            view = cv2.flip(bgr, 1)   # chỉ lật ảnh hiển thị như gương; keypoint vẫn từ ảnh gốc như lúc train
            if state == "count":
                shown = [(f"Chuẩn bị... {3 - int(now - t0)}", YELLOW)]
            elif state == "rec":
                shown = [("● ĐANG GHI, hãy ký", RED)]
            else:
                shown = lines
            cv2.imshow("VSL demo", put_lines(view, shown))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and state == "idle":
                state, t0 = "count", now
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()