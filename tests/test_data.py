import unicodedata
import pandas as pd
from vsl.data import fix_label, base_id, make_splits

def test_fix_label():
    assert fix_label("C†ch ly") == "Cách ly"
    assert fix_label("Nhçn") == "Nhìn"
    assert fix_label(unicodedata.normalize("NFD", "Bệnh viện")) == "Bệnh viện"
    assert fix_label("Ủng hộ") == "Ủng hộ"

def test_base_id():
    assert base_id("575575_3.mp4") == base_id("575575.mp4") == "575575"

def test_make_splits_disjoint_and_covers_every_class():
    meta = pd.DataFrame([(lab, f"{lab}{i:02d}") for lab in "abc" for i in range(10)],
                        columns=["label", "base_id"])
    s = make_splits(meta)
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(meta.base_id)
    for split in ("val", "test"):
        assert meta[meta.base_id.isin(s[split])].label.nunique() == 3
    assert make_splits(meta) == s   # cùng seed → cùng kết quả