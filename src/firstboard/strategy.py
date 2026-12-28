"""冻结的策略定义：时间切分、及格线、买卖纪律与每日选股。

以下参数全部只依据样本内（2019-2023）的留一年交叉验证确定，样本外结果不回流修改。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import scoring
from .engine import Costs, Entry, Exit, Market, simulate
from .factors import Filters
from .store import ROOT

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2023-12-31")
OOS_START = pd.Timestamp("2024-01-01")
MODEL_PATH = ROOT / "config" / "scorecard.json"


@dataclass(frozen=True)
class Strategy:
    min_market: float = 90.0        # 情绪及格线：情绪分低于此值全体空仓
    min_score: float = 95.0         # 个股及格线：综合分低于此值不选
    top_k: int = 3                  # 每日最多 3 只
    entry: Entry = field(default_factory=lambda: Entry("dip", -0.05, 0.05, 0.0))
    exit: Exit = field(default_factory=lambda: Exit(stop=0.10, take=0.05, max_hold=5, at="close", ride_limit=True))
    costs: Costs = field(default_factory=Costs)
    filters: Filters = field(default_factory=Filters)


DEFAULT = Strategy()
# 对照：放弃高胜率、追求盈亏比的离场方式
TREND_EXIT = Exit(stop=0.08, take=None, max_hold=3, at="close", ride_limit=True)


def training_target(market: Market, cands: pd.DataFrame, s: Strategy = DEFAULT) -> pd.Series:
    trades = simulate(market, cands.row, s.entry, s.exit, s.costs)
    return cands.row.map(trades.set_index("row").net)


def fit_model(market: Market, cands: pd.DataFrame, sentiment: pd.DataFrame, years=None, features=scoring.FEATURES,
              target: pd.Series | None = None, s: Strategy = DEFAULT) -> dict:
    """在给定年份（默认全部样本内）上拟合打分卡。"""
    years = range(IS_START.year, IS_END.year + 1) if years is None else years
    mask = cands.date.dt.year.isin(list(years))
    target = training_target(market, cands, s) if target is None else target
    # 出场日落在训练区间之后的样本会带入区间外价格，剔除每段末尾 10 个交易日的信号
    cal = market.calendar
    for y in years:
        if y + 1 not in years:
            tail = cal[cal.year == y][-10:]
            mask &= ~cands.date.isin(tail)
    return scoring.fit(cands[mask], target[mask], sentiment, features=list(features))


def select(cands: pd.DataFrame, model: dict, sentiment: pd.DataFrame, s: Strategy = DEFAULT) -> pd.DataFrame:
    """应用两道及格线，返回每日 0~top_k 只。并列时按代码排序，保证可复现。"""
    scored = cands.join(scoring.score(model, cands))
    scored["market_score"] = scored.date.map(scoring.market_score(model, sentiment))
    ok = (scored.market_score >= s.min_market) & (scored.score >= s.min_score)
    picked = scored[ok].sort_values(["date", "raw", "code"], ascending=[True, False, True])
    return picked.groupby("date").head(s.top_k)


def run(market: Market, picks: pd.DataFrame, s: Strategy = DEFAULT) -> pd.DataFrame:
    return simulate(market, picks.row, s.entry, s.exit, s.costs)


def in_range(df: pd.DataFrame, start, end, col: str = "signal_date") -> pd.DataFrame:
    return df[(df[col] >= pd.Timestamp(start)) & (df[col] <= pd.Timestamp(end))]


def reasons_for_cash(market_score: float, n_candidates: int, best: float | None, s: Strategy = DEFAULT) -> list[str]:
    out = []
    if np.isnan(market_score) or market_score < s.min_market:
        out.append(f"市场情绪分 {market_score:.1f} 低于及格线 {s.min_market:.0f}")
    if n_candidates == 0:
        out.append("当日没有通过硬性过滤的首板")
    elif best is not None and best < s.min_score:
        out.append(f"最高综合分 {best:.1f} 低于及格线 {s.min_score:.0f}")
    return out
