"""Sinh tests/fixtures/features_cases.json: input + output mong đợi của frame_vector / resample.

Chạy lại mỗi khi sửa vsl/features.py:  python tests/make_fixtures.py
File JSON này là "đáp án" mà bản JS (web/features.js) phải khớp.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsl.features import D, frame_vector, resample  # noqa: E402

rng = np.random.default_rng(2026)


def arr(shape, lo=0.2, hi=0.8):
    return np.round(rng.uniform(lo, hi, shape), 5).astype(np.float32)   # làm tròn cho file gọn


def pose_with_shoulders(aspect=1.0):
    p = arr((33, 3))
    p[11, :2] = (0.5 + 0.12 / aspect, 0.45)   # hai vai cách nhau như người thật
    p[12, :2] = (0.5 - 0.12 / aspect, 0.45)
    return p


def tolist(a):
    return None if a is None else np.round(np.asarray(a, dtype=np.float64), 6).tolist()


frame_cases = []
for name, aspect, has_pose, has_l, has_r in [
    ("full_square",        1.0,       True,  True,  True),
    ("missing_left_hand",  1.0,       True,  False, True),
    ("missing_both_hands", 1.0,       True,  False, False),
    ("webcam_640x480",     640 / 480, True,  True,  True),
    ("no_pose",            1.0,       False, True,  True),
]:
    pose = pose_with_shoulders(aspect) if has_pose else None
    left = arr((21, 3)) if has_l else None
    right = arr((21, 3)) if has_r else None
    out = frame_vector(pose, left, right, aspect=aspect)
    frame_cases.append({"name": name, "aspect": aspect,
                        "pose": tolist(pose), "left": tolist(left), "right": tolist(right),
                        "expected": tolist(out)})

seq = np.round(rng.normal(size=(75, D)), 5).astype(np.float32)
resample_cases = [
    {"name": "75_to_30", "T": 30, "input": tolist(seq), "expected": tolist(resample(seq, 30))},
    {"name": "1_to_30", "T": 30, "input": tolist(seq[:1]), "expected": tolist(resample(seq[:1], 30))},
]

out_path = ROOT / "tests" / "fixtures" / "features_cases.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"D": D, "frame_cases": frame_cases, "resample_cases": resample_cases}),
                    encoding="utf-8")

# tự kiểm tra: đọc lại, tính lại, phải khớp
data = json.loads(out_path.read_text(encoding="utf-8"))
for c in data["frame_cases"]:
    got = frame_vector(*(None if c[k] is None else np.array(c[k], dtype=np.float32)
                         for k in ("pose", "left", "right")), aspect=c["aspect"])
    assert (got is None) == (c["expected"] is None), c["name"]
    if got is not None:
        np.testing.assert_allclose(got, c["expected"], atol=1e-5, err_msg=c["name"])
print(f"Đã ghi {out_path.relative_to(ROOT)}: {len(frame_cases)} frame cases, "
      f"{len(resample_cases)} resample cases, {out_path.stat().st_size / 1024:.0f} KB")