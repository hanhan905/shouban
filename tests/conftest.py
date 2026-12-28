import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def make_panel(rows: list[dict]) -> pd.DataFrame:
    """构造引擎所需的最小面板。rows 按 code、date 排好。"""
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    if "adj" not in df:
        df["adj"] = 1.0
    if "preclose" not in df:
        df["preclose"] = df.groupby("code").close.shift(1)
    if "is_up" not in df:
        df["is_up"] = df.close >= df.up_limit - 1e-4
    return df.sort_values(["code", "date"]).reset_index(drop=True)
