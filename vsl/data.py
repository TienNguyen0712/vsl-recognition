import re
import unicodedata

import numpy as np
import pandas as pd

# Ký tự gốc bị mã hóa cp437 rồi đọc nhầm thành Mac Roman
BAD = "†Ö¢ì°£ÇÉç"


def fix_label(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return "".join(c.encode("mac_roman").decode("cp437") if c in BAD else c for c in s)


def base_id(filename: str) -> str:
    return re.sub(r"(_\d+)?\.mp4$", "", filename)


def make_splits(meta: pd.DataFrame, seed: int = 42) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for label in sorted(meta.label.unique()):
        ids = sorted(meta.loc[meta.label == label, "base_id"].unique())
        n = len(ids)
        if n < 3:
            raise ValueError(f"Lớp {label!r} chỉ có {n} mã gốc, không đủ chia train/val/test")
        ids = [str(x) for x in rng.permutation(ids)]
        k = max(1, round(0.15 * n))
        out["val"] += ids[:k]
        out["test"] += ids[k:2 * k]
        out["train"] += ids[2 * k:]
    return out