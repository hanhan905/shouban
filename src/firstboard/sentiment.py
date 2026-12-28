"""市场情绪：由全市场日线自下而上聚合，第 T 行只用 T 日收盘及之前的数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_sentiment(panel: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """返回以日期为索引的情绪表。ST、退市整理与上市初期无涨跌幅限制的股票不计入。"""
    cols = ["code", "date", "ret", "open_gap", "is_up", "touched", "broke", "is_down", "boards", "amount", "one_word"]
    p = panel.loc[~panel.is_st & ~panel.delisting & panel.up_limit.notna(), cols]
    g = p.groupby("date")
    s = pd.DataFrame(
        {
            "n_stocks": g.size(),
            "n_up": g.is_up.sum(),
            "n_touch": g.touched.sum(),
            "n_broke": g.broke.sum(),
            "n_down": g.is_down.sum(),
            "max_board": g.boards.max(),
            "n_multi": p.boards.ge(2).groupby(p.date).sum(),
            "adv_ratio": p.ret.gt(0).groupby(p.date).mean(),
            "median_ret": g.ret.median(),
            "amount": g.amount.sum(),
        }
    )
    s["broke_rate"] = s.n_broke / s.n_touch.replace(0, np.nan)
    s["promote_rate"] = s.n_multi / s.n_up.shift(1).replace(0, np.nan)

    # 昨日涨停股今日表现（按个股上一根K线，跨停牌的剔除）
    calendar = pd.Series(np.arange(len(s)), index=s.index)
    prev = p[["is_up", "boards", "one_word"]].groupby(p.code).shift(1)
    prev_date = p.date.groupby(p.code).shift(1)
    contiguous = p.date.map(calendar) - prev_date.map(calendar) == 1
    was_up = prev.is_up.eq(True) & contiguous
    s["up_premium_open"] = p.open_gap[was_up].groupby(p.date[was_up]).mean()
    s["up_premium_close"] = p.ret[was_up].groupby(p.date[was_up]).mean()
    first = was_up & (prev.boards == 1) & ~prev.one_word.eq(True)
    s["first_premium_close"] = p.ret[first].groupby(p.date[first]).mean()
    s["first_intraday"] = ((1 + p.ret[first]) / (1 + p.open_gap[first]) - 1).groupby(p.date[first]).mean()

    for c in ("up_premium_close", "first_premium_close", "first_intraday", "promote_rate", "broke_rate", "n_up"):
        s[f"{c}_ma3"] = s[c].rolling(3, min_periods=3).mean()
        s[f"{c}_ma5"] = s[c].rolling(5, min_periods=5).mean()
    s["amount_ratio"] = s.amount / s.amount.rolling(20, min_periods=20).mean()

    for symbol, tag in (("sh000001", "sh"), ("sh000852", "zz1000")):
        x = index[index.code == symbol].set_index("date").close.sort_index()
        s[f"{tag}_ret"] = x.pct_change().reindex(s.index)
        s[f"{tag}_ret5"] = x.pct_change(5).reindex(s.index)
        s[f"{tag}_bias20"] = (x / x.rolling(20).mean() - 1).reindex(s.index)
    return s
