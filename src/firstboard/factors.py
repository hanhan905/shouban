"""首板候选：硬性过滤、板块共振与个股因子。全部以 T 日收盘为信号时刻。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .panel import overhead_supply


@dataclass(frozen=True)
class Filters:
    """硬性过滤（不参与优化，来自交易制度与游资共识的排除项）。"""

    min_age: int = 120              # 剔除次新：上市不足 120 根K线
    min_amount20: float = 3e7       # 近 20 日均成交额下限（元）
    min_float_cap: float = 1.5e9    # 流通市值下限（元）
    max_float_cap: float = 5e10     # 流通市值上限（元）
    min_price: float = 2.0          # 远离面值退市
    max_one_word10: int = 0         # 近 10 日不得出现一字板


def sector_table(panel: pd.DataFrame, level: str = "sw2") -> pd.DataFrame:
    """每日×行业：涨停数、行业涨幅中位数、行业内最高板，以及前两日的涨停热度。"""
    p = panel.loc[
        ~panel.is_st & ~panel.delisting & panel.up_limit.notna() & (panel[level] != ""),
        ["date", level, "is_up", "touched", "ret", "boards"],
    ]
    g = p.groupby(["date", level], observed=True)
    t = pd.DataFrame(
        {
            "sec_size": g.size(),
            "sec_ups": g.is_up.sum(),
            "sec_touch": g.touched.sum(),
            "sec_ret": g.ret.median(),
            "sec_maxboard": g.boards.max(),
        }
    )
    t["sec_up_ratio"] = t.sec_ups / t.sec_size
    t["sec_rank"] = t.groupby("date").sec_ups.rank(ascending=False, method="min")
    t["sec_ret_rank"] = t.groupby("date").sec_ret.rank(ascending=False, pct=True)
    wide = t.sec_ups.unstack(level).fillna(0)
    prev2 = (wide.shift(1).fillna(0) + wide.shift(2).fillna(0)).stack().rename("sec_ups_prev2")
    return t.join(prev2).reset_index()


def tradable_mask(panel: pd.DataFrame, f: Filters = Filters()) -> pd.Series:
    return (
        ~panel.is_st
        & ~panel.delisting
        & panel.up_limit.notna()
        & (panel.age >= f.min_age)
        & (panel.amount20 >= f.min_amount20)
        & panel.float_cap.between(f.min_float_cap, f.max_float_cap)
        & (panel.close >= f.min_price)
        & (panel.one_word10 <= f.max_one_word10)
        & ~panel.ex_unparsed
        & ~panel.is_ex
    )


def first_board_candidates(panel: pd.DataFrame, sentiment: pd.DataFrame, f: Filters = Filters(),
                           dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """当日首板（昨日未涨停、今日收盘封住、非一字）且通过硬过滤的股票，附带因子。

    `row` 列保存其在面板中的行号，供回测引擎定位后续K线。
    """
    mask = panel.is_up & (panel.boards == 1) & ~panel.one_word & tradable_mask(panel, f)
    if dates is not None:
        mask &= panel.date.isin(dates)
    rows = np.flatnonzero(mask.to_numpy())
    c = panel.iloc[rows].copy()
    c["row"] = rows
    sec = sector_table(panel if dates is None else panel[panel.date >= dates.min() - pd.Timedelta(days=20)])
    c = c.merge(sec, on=["date", "sw2"], how="left")
    c["sec_others"] = c.sec_ups - 1
    c["overhead"] = overhead_supply(panel, c.row.to_numpy())
    c["log_cap"] = np.log10(c.float_cap)
    c["wide"] = (c.limit_pct > 0.15).astype(int)
    c["dip"] = c.low_ret / c.limit_pct          # 当日最深回撤，按涨停幅度归一
    c["gap"] = c.open_gap / c.limit_pct
    c["t_shape"] = (c.open >= c.up_limit - 1e-4).astype(int)
    keep = [x for x in sentiment.columns if x not in ("amount",)]
    c = c.merge(sentiment[keep].add_prefix("mkt_"), left_on="date", right_index=True, how="left")
    return c.reset_index(drop=True)
