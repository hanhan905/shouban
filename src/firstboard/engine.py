"""严格 T+1 的单笔交易模拟与组合净值。

成交规则（日线级别，全部按不利方向处理）：
- 信号日 T 收盘后产生；最早 T+1 买入，买入日的下一交易日起才能卖出。
- T+1 停牌、开盘即涨停（买不到）或不满足竞价区间的，放弃该笔。
- 同一根K线内止损与止盈都触及时，先按止损成交。
- 跌停一字当日无法卖出；收盘封死跌停时也不能按收盘价卖出，顺延到下一交易日。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .rules import round_price

EPS = 1e-4
STAMP_CUT = np.datetime64("2023-08-28")


@dataclass(frozen=True)
class Costs:
    commission: float = 0.00025   # 单边佣金
    slippage: float = 0.0015      # 单边滑点
    stamp_before: float = 0.001   # 2023-08-28 之前的卖出印花税
    stamp_after: float = 0.0005

    def stamp(self, date) -> float:
        return self.stamp_after if np.datetime64(date) >= STAMP_CUT else self.stamp_before

    def net(self, gross: float, sell_date) -> float:
        """gross 为不含费的价格收益率，返回扣除双边佣金、滑点与印花税后的收益率。"""
        paid = (1 + self.slippage) * (1 + self.commission)
        received = (1 + gross) * (1 - self.slippage) * (1 - self.commission - self.stamp(sell_date))
        return received / paid - 1


@dataclass(frozen=True)
class Entry:
    """mode:
    open   T+1 集合竞价按开盘价买入，开盘涨幅需落在 [gap_lo, gap_hi]
    dip    T+1 挂低吸限价单 T收盘×(1+level)，低开时按开盘价成交
    break  T+1 弱转强突破单：上穿 T收盘×(1+level) 时买入
    board  T 日打板：以涨停价排板，T 日触板即视为成交（含炸板）
    """

    mode: str = "open"
    gap_lo: float = -0.03
    gap_hi: float = 0.05
    level: float = 0.0


@dataclass(frozen=True)
class Exit:
    stop: float | None = 0.05       # 相对买入价的止损幅度
    take: float | None = None       # 相对买入价的止盈幅度
    max_hold: int = 1               # 可卖出的第几个交易日强制离场
    at: str = "close"               # 到期离场时点：open / close
    ride_limit: bool = True         # 到期日收盘仍涨停则继续持有
    hard_cap: int = 10              # ride_limit 的最长持有日数


class Market:
    """把面板转为数组并建立交易日历，供逐笔模拟快速访问。"""

    def __init__(self, panel: pd.DataFrame):
        self.panel = panel
        self.calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
        self.day = self.calendar.get_indexer(panel.date)
        self.code = panel.code.to_numpy()
        for c in ("open", "high", "low", "close", "adj", "up_limit", "down_limit", "preclose"):
            setattr(self, c, panel[c].to_numpy(dtype=float))
        self.is_up = panel.is_up.to_numpy()
        self.date = panel.date.to_numpy()
        self.n = len(panel)

    def same_code(self, i: int, j: int) -> bool:
        return 0 <= j < self.n and self.code[i] == self.code[j]


def _enter(m: Market, t: int, e: Entry) -> tuple[int, float] | None:
    """返回 (买入K线行号, 买入价)，无法成交返回 None。"""
    if e.mode == "board":
        gap = m.open[t] / m.preclose[t] - 1
        if m.low[t] >= m.up_limit[t] - EPS or not e.gap_lo <= gap <= e.gap_hi:
            return None
        return (t, m.up_limit[t]) if m.high[t] >= m.up_limit[t] - EPS else None
    b = t + 1
    if not m.same_code(t, b) or m.day[b] != m.day[t] + 1:
        return None
    ref = m.close[t] * m.adj[t] / m.adj[b]
    limit = m.up_limit[b]
    if np.isnan(limit) or m.open[b] >= limit - EPS:
        return None
    gap = m.open[b] / ref - 1
    if not e.gap_lo - 1e-9 <= gap <= e.gap_hi + 1e-9:
        return None
    if e.mode == "open":
        return b, m.open[b]
    price = float(round_price(ref * (1 + e.level)))
    if e.mode == "dip":
        if m.open[b] <= price + EPS:
            return b, m.open[b]
        return (b, price) if m.low[b] < price - EPS else None
    if e.mode == "break":
        if price >= limit - EPS:
            return None
        if m.open[b] >= price - EPS:
            return b, m.open[b]
        return (b, price) if m.high[b] > price + EPS else None
    raise ValueError(e.mode)


def _leave(m: Market, b: int, buy: float, x: Exit) -> tuple[int, float, str] | None:
    """返回 (卖出K线行号, 卖出价, 原因)；数据结束仍未离场返回 None。"""
    i, held = b, 0
    while True:
        i += 1
        if not m.same_code(b, i):
            last = i - 1
            if m.day[last] >= len(m.calendar) - 30:
                return None
            return (last, m.close[last], "退市/停牌至终止") if last > b else None
        held += 1
        if m.high[i] <= m.down_limit[i] + EPS:
            continue
        base = buy * m.adj[b] / m.adj[i]
        if x.at == "open" and held >= x.max_hold:
            return i, m.open[i], "到期开盘"
        if x.stop is not None:
            stop = base * (1 - x.stop)
            if m.open[i] <= stop:
                if m.open[i] > m.down_limit[i] + EPS:
                    return i, m.open[i], "跳空止损"
            elif m.low[i] <= stop:
                return i, stop, "止损"
        if x.take is not None:
            take = base * (1 + x.take)
            if m.open[i] >= take:
                return i, m.open[i], "跳空止盈"
            if m.high[i] >= take:
                return i, take, "止盈"
        if held >= x.max_hold and m.close[i] > m.down_limit[i] + EPS:
            if x.ride_limit and m.is_up[i] and held < x.hard_cap:
                continue
            return i, m.close[i], "到期收盘"


def simulate(m: Market, rows, entry: Entry, exit_: Exit, costs: Costs = Costs()) -> pd.DataFrame:
    """对每个信号行独立模拟一笔交易。"""
    out = []
    for t in rows:
        t = int(t)
        got = _enter(m, t, entry)
        if got is None:
            continue
        b, buy = got
        left = _leave(m, b, buy, exit_)
        if left is None:
            continue
        s, sell, why = left
        gross = sell * m.adj[s] / (buy * m.adj[b]) - 1
        out.append((t, b, s, m.code[t], m.date[t], m.date[b], m.date[s], buy, sell, m.day[s] - m.day[b], gross,
                    costs.net(gross, m.date[s]), why))
    return pd.DataFrame(out, columns=["row", "buy_row", "sell_row", "code", "signal_date", "buy_date", "sell_date",
                                      "buy", "sell", "hold_days", "gross", "net", "reason"])


def equity_curve(m: Market, trades: pd.DataFrame, start, end, weight: float = 1 / 3,
                 costs: Costs = Costs()) -> pd.DataFrame:
    """组合净值：每笔占用当时权益的 weight，现金不足则缩量至剩余现金；逐日按收盘价盯市。"""
    days = m.calendar[(m.calendar >= pd.Timestamp(start)) & (m.calendar <= pd.Timestamp(end))]
    buys = {d: g for d, g in trades.groupby("buy_date")}
    cash, nav, positions, rows, traded = 1.0, 1.0, [], [], 0.0
    for d in days:
        spent = 0.0
        # 先买后卖：当日买入多在开盘，当日卖出多在盘中/收盘，不允许用当日卖出资金开盘买入
        for r in buys.get(d, pd.DataFrame()).itertuples():
            size = min(nav * weight, cash)
            if size <= 1e-6:
                continue
            cash -= size
            spent += size
            positions.append([r.buy_row, r.sell_row, size, r.net, r.buy])
        keep = []
        for p in positions:
            if m.date[p[1]] <= np.datetime64(d) and p[0] != p[1]:
                proceeds = p[2] * (1 + p[3])
                cash += proceeds
                spent += proceeds
            else:
                keep.append(p)
        positions = keep
        value = 0.0
        for buy_row, sell_row, size, _, buy in positions:
            j = buy_row
            while j + 1 < sell_row and m.date[j + 1] <= np.datetime64(d):
                j += 1
            value += size * m.close[j] * m.adj[j] / (buy * m.adj[buy_row])
        new_nav = cash + value
        rows.append((d, new_nav, value / new_nav, spent / nav))
        nav = new_nav
    return pd.DataFrame(rows, columns=["date", "nav", "exposure", "turnover"]).set_index("date")


__all__ = ["Costs", "Entry", "Exit", "Market", "simulate", "equity_curve", "replace"]
