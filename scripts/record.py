"""Quay clip thủ ngữ bằng webcam: hiện từ, đếm ngược, ghi vài giây, tự đặt tên file.

Chạy từ thư mục gốc repo:
    python scripts/record.py --person tien --takes 2
Phím (bấm khi cửa sổ video đang được chọn):
    SPACE = quay clip này   R = quay lại clip vừa xong   S = bỏ qua   Q = thoát
File đã có sẽ được bỏ qua, nên có thể dừng giữa chừng rồi chạy lại.
"""
import argparse
import time
import unicodedata
from pathlib import Path

import cv2

WORDS = ["Cảm ơn", "Mời vào", "Nhớ", "Đi", "Chạy", "Ăn", "Nghe", "Nhìn", "Khóc", "Thức dậy",
         "Nghỉ ngơi", "Ăn mừng", "Rẽ trái", "Chậm lại", "Phía sau", "Xa", "Nhà", "Trường học",
         "Rau", "Cá", "Con gấu", "Chân", "Trưa", "Chiều", "Xúc động"]


def slug(word: str) -> str:
    """'Trường học' -> 'truong-hoc' (cv2.putText không vẽ được chữ có dấu)."""
    s = unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return "-".join(s.lower().split())


def overlay(frame, lines, color=(255, 255, 255)):
    for i, t in enumerate(lines):
        org = (20, 40 + 40 * i)
        cv2.putText(frame, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return frame


def show(cap, lines, color=(255, 255, 255)):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Không đọc được frame từ webcam")
    # chỉ lật gương khi HIỂN THỊ cho dễ nhìn; frame ghi vào file giữ nguyên như camera thấy
    cv2.imshow("record", overlay(cv2.flip(frame, 1), lines, color))
    return frame, cv2.waitKey(1) & 0xFF


def record_clip(cap, seconds):
    frames, t0 = [], time.time()
    while time.time() - t0 < seconds:
        frame, _ = show(cap, ["REC"], (0, 0, 255))
        frames.append(frame)
    return frames, len(frames) / seconds      # fps thật đo được, webcam hay báo sai CAP_PROP_FPS


def save(frames, fps, path):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="tên người ký, không dấu, vd: tien, ref, ban1")
    ap.add_argument("--takes", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--out", default="data/webcam/raw")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--words", nargs="+", help="chỉ quay các từ này, viết dạng không dấu, vd: nho truong-hoc")
    a = ap.parse_args()

    assert len({slug(w) for w in WORDS}) == len(WORDS), "hai từ trùng tên file"
    unknown = set(a.words or []) - {slug(w) for w in WORDS}
    if unknown:
        raise SystemExit(f"Không có từ này trong WORDS: {unknown}")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path_of = lambda w, k: out_dir / f"{a.person}_{slug(w)}_{k}.mp4"
    # todo = [(w, k) for w in WORDS for k in range(1, a.takes + 1) if not path_of(w, k).exists()]
    todo = [(w, k) for w in WORDS if not a.words or slug(w) in a.words
            for k in range(1, a.takes + 1) if not path_of(w, k).exists()]
    print(f"Còn {len(todo)} clip cần quay cho '{a.person}'")

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("Không mở được webcam")
    i = 0
    try:
        while i < len(todo):
            word, k = todo[i]
            print(f"[{i + 1}/{len(todo)}] {word}  (lần {k})")
            while True:
                _, key = show(cap, [f"{slug(word)}  ({k}/{a.takes})",
                                    "SPACE quay | R quay lai clip truoc | S bo qua | Q thoat"])
                if key in (ord(" "), ord("s"), ord("q")) or (key == ord("r") and i > 0):
                    break
            if key == ord("q"):
                break
            if key == ord("s"):
                i += 1
                continue
            if key == ord("r"):                  # xóa clip vừa quay, lùi lại một bước
                i -= 1
                path_of(*todo[i]).unlink(missing_ok=True)
                continue
            for n in (3, 2, 1):                  # đếm ngược, không ghi
                t = time.time()
                while time.time() - t < 1:
                    show(cap, [f"{slug(word)}", str(n)], (0, 255, 255))
            frames, fps = record_clip(cap, a.seconds)
            save(frames, fps, path_of(word, k))
            print(f"   đã lưu {path_of(word, k).name}: {len(frames)} frame, {fps:.1f} fps")
            i += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()