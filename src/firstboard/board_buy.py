"""首板当天打板的研究实现。选股只使用 T-1 及以前的数据，加上 T 日开盘价。

观察名单在开盘时确定，最多 3 只。名单内的股票若盘中触及涨停且开盘未封死，按涨停价买入。
日线无法知道触板先后，因此不从全天触板名单里事后挑选。
本模块不读取、也不改写冻结策略的 config/scorecard.json。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import Costs, Entry, Exit, Market, simulate
from .factors import Filters

IS_START, IS_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2023-12-31")
OOS_START, OOS_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2026-12-25")

MARKET_FEATURES = [
    "mkt_up_premium_close_ma5",
    "mkt_adv_ratio",
    "mkt_first_intraday",
    "mkt_median_ret",
    "mkt_zz1000_ret",
    "mkt_sh_bias20",
    "mkt_broke_rate",
    "mkt_promote_rate_ma3",
    "mkt_n_up",
    "mkt_n_down",
    "mkt_max_board",
    "mkt_amount_ratio",
]
STOCK_FEATURES = [
    "pre_ret5",
    "pre_ret20",
    "pre_ret60",
    "pre_bias20",
    "pre_to_high60",
    "ups20",
    "fails20",
    "pre_amp10",
    "shrink",
    "pre_turn5",
    "open_gap",
    "log_cap_prev",
    "wide",
    "sec_ups_prev2",
]
FEATURES = MARKET_FEATURES + STOCK_FEATURES

# 开盘即可执行的买入：开盘未到涨停，盘中最高价触及涨停，按涨停价成交。
BOARD_ENTRY = Entry("board", -0.21, 0.21, 0.0)


@dataclass(frozen=True)
class BoardRule:
    min_market: float
    min_score: float
    exit: Exit
    top_k: int = 3
    costs: Costs = Costs()


def _shift_code(panel: pd.DataFrame, col: str) -> pd.Series:
    return panel.groupby("code", sort=False)[col].shift(1)


def prev_sentiment(sentiment: pd.DataFrame) -> pd.DataFrame:
    """T 日开盘前只能看到上一交易日收盘后的情绪。"""
    return sentiment.shift(1)


def sector_prev2(panel: pd.DataFrame) -> pd.DataFrame:
    """行业在 T-1 与 T-2 的涨停家数之和。不含 T 日。"""
    p = panel.loc[
        ~panel.is_st & ~panel.delisting & panel.up_limit.notna() & (panel.sw2 != ""),
        ["date", "sw2", "is_up"],
    ]
    ups = p.groupby(["date", "sw2"], observed=True).is_up.sum().unstack("sw2").fillna(0)
    prev2 = ups.shift(1).fillna(0) + ups.shift(2).fillna(0)
    out = prev2.stack().rename("sec_ups_prev2").reset_index()
    return out


def open_universe(panel: pd.DataFrame, sentiment: pd.DataFrame, dates: pd.DatetimeIndex,
                  f: Filters = Filters()) -> pd.DataFrame:
    """开盘时可交易、且昨日未涨停的股票。过滤条件全部在触板前可知。"""
    prev_up = _shift_code(panel, "is_up").eq(True)
    prev_cap = _shift_code(panel, "float_cap")
    prev_bias = _shift_code(panel, "bias20")
    prev_high = _shift_code(panel, "to_high60")
    mask = (
        panel.date.isin(dates)
        & ~panel.is_st
        & ~panel.delisting
        & panel.up_limit.notna()
        & (panel.age >= f.min_age)
        & (panel.amount20 >= f.min_amount20)
        & prev_cap.between(f.min_float_cap, f.max_float_cap)
        & (panel.preclose >= f.min_price)
        & (panel.one_word10 <= f.max_one_word10)
        & ~panel.ex_unparsed
        & ~panel.is_ex
        & ~prev_up
        & (panel.open < panel.up_limit - 1e-4)
    )
    rows = np.flatnonzero(mask.to_numpy())
    c = panel.iloc[rows][
        ["date", "code", "open", "preclose", "up_limit", "limit_pct", "open_gap", "high", "low", "close",
         "pre_ret5", "pre_ret20", "pre_ret60", "ups20", "fails20", "pre_amp10", "shrink", "pre_turn5", "sw2",
         "is_up", "touched", "broke"]
    ].copy()
    c["row"] = rows
    c["pre_bias20"] = prev_bias.to_numpy()[rows]
    c["pre_to_high60"] = prev_high.to_numpy()[rows]
    c["log_cap_prev"] = np.log10(prev_cap.to_numpy()[rows])
    c["wide"] = (c.limit_pct > 0.15).astype(int)
    c["buyable_touch"] = (c.high >= c.up_limit - 1e-4) & (c.low < c.up_limit - 1e-4)
    sec = sector_prev2(panel)
    c = c.merge(sec, on=["date", "sw2"], how="left")
    prev = prev_sentiment(sentiment)
    keep = [x.removeprefix("mkt_") for x in MARKET_FEATURES]
    c = c.merge(prev[keep].add_prefix("mkt_"), left_on="date", right_index=True, how="left")
    return c.reset_index(drop=True)


def touched_training_rows(universe: pd.DataFrame) -> pd.DataFrame:
    """训练样本：开盘名单里后来确实触板、且非一字的股票。特征仍是触板前口径。"""
    return universe[universe.buyable_touch].copy()


def trade_target(market: Market, rows: pd.Series, exit_: Exit, costs: Costs = Costs()) -> pd.Series:
    trades = simulate(market, rows, BOARD_ENTRY, exit_, costs)
    return rows.map(trades.set_index("row").net)


def score_frame(model: dict, frame: pd.DataFrame) -> pd.DataFrame:
    from . import scoring

    scored = frame.join(scoring.score(_score_model(model), frame))
    return scored


def _score_model(model: dict) -> dict:
    """scoring.score 需要完整模型字段；市场分另算。"""
    return model


def market_scores(model: dict, sentiment: pd.DataFrame) -> pd.Series:
    from . import scoring

    prev = prev_sentiment(sentiment)
    # market_score 读取不带 mkt_ 前缀的列名
    return scoring.market_score(model, prev)


def select_watchlist(universe: pd.DataFrame, model: dict, sentiment: pd.DataFrame, rule: BoardRule) -> pd.DataFrame:
    """开盘确定最多 top_k 只。排序只用触板前分数，不看当天是否触板。"""
    if universe.empty:
        return universe
    scored = score_frame(model, universe)
    mscore = market_scores(model, sentiment)
    scored["market_score"] = scored.date.map(mscore)
    ok = (scored.market_score >= rule.min_market) & (scored.score >= rule.min_score)
    picked = scored[ok].sort_values(["date", "raw", "code"], ascending=[True, False, True])
    return picked.groupby("date", sort=True).head(rule.top_k)


def simulate_watchlist(market: Market, watch: pd.DataFrame, rule: BoardRule,
                       fill: str = "touch") -> pd.DataFrame:
    """fill=touch：触板即成交。fill=adverse：炸板全部成交，收盘封住的板按稳定哈希保留约 40%。"""
    if watch.empty:
        return pd.DataFrame()
    rows = []
    for rec in watch.itertuples():
        if not bool(rec.buyable_touch):
            continue
        if fill == "adverse" and bool(rec.is_up):
            key = f"{rec.code}-{pd.Timestamp(rec.date).date()}"
            if (sum(ord(ch) for ch in key) % 100) >= 40:
                continue
        rows.append(int(rec.row))
    if not rows:
        return pd.DataFrame()
    trades = simulate(market, rows, BOARD_ENTRY, rule.exit, rule.costs)
    if trades.empty:
        return trades
    meta = watch.set_index("row")
    trades["broke"] = trades.row.map(meta.broke).astype(bool)
    trades["sealed"] = trades.row.map(meta.is_up).astype(bool)
    return trades


def year_tail_mask(dates: pd.Series, calendar: pd.DatetimeIndex, years) -> pd.Series:
    mask = pd.Series(True, index=dates.index)
    for y in years:
        tail = calendar[calendar.year == y][-10:]
        mask &= ~dates.isin(tail)
    return mask
