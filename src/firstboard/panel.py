"""日线面板：把原始K线加工成「每只股票每个交易日」一行的特征。

时点约定：第 T 行的所有列只使用 T 日收盘及之前的数据。名字带 `pre_` 的列只用到 T-1。
滚动窗口以该股自身的交易K线计数（停牌日不占位）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rules, store

EPS = 1e-4
TRUNCATED_AGE = 10_000  # 首根K线早于缓存起点的老股票，上市天数记为一个大数


# ---------------------------------------------------------------- ST 与行业（按时点）

def _asof(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    left, right = (
        x.assign(date=x.date.astype("datetime64[ns]"), code=x.code.astype(str)) for x in (left, right)
    )
    return pd.merge_asof(left, right, on="date", by="code")


def st_flags(df: pd.DataFrame, sz_names: pd.DataFrame, sh_events: pd.DataFrame, universe: pd.DataFrame) -> np.ndarray:
    """逐行 ST/退市整理状态。深市用更名历史，沪市用巨潮公告事件。"""
    is_bad = lambda s: s.str.contains("ST|退", regex=True)
    sz = sz_names.sort_values(["code", "date"], kind="stable")
    sz_ev = pd.DataFrame({"code": sz.code, "date": sz.date, "st": is_bad(sz.name_after)})
    first = sz.drop_duplicates("code", keep="first")
    sz_init = pd.DataFrame({"code": first.code, "date": pd.Timestamp("1990-01-01"), "st": is_bad(first.name_before)})
    # 公告日收盘后披露，次一交易日停牌/生效；戴帽按公告日起算（保守），摘帽按公告后第 2 天起算
    sh = sh_events.copy()
    if sh.empty:
        sh = pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                           "title": pd.Series(dtype=str), "st": pd.Series(dtype=bool)})
    else:
        sh["st"] = sh.title.str.contains("实施")
        sh["date"] = sh.date + pd.to_timedelta(np.where(sh.st, 0, 2), unit="D")
    events = pd.concat([sz_init, sz_ev, sh[["code", "date", "st"]]], ignore_index=True)
    # 没有任何事件记录、但当前名称带 ST 的（早于公告检索起点戴帽），视为一直是 ST
    known = set(events.code)
    orphan = universe[is_bad(universe.name.fillna("")) & ~universe.code.isin(known)]
    events = pd.concat(
        [events, pd.DataFrame({"code": orphan.code, "date": pd.Timestamp("1990-01-01"), "st": True})], ignore_index=True
    ).sort_values("date", kind="stable")
    left = df[["code", "date"]].reset_index().sort_values("date", kind="stable")
    merged = _asof(left, events)
    return merged.set_index("index").st.reindex(df.index).eq(True).to_numpy()


def industry_asof(df: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    """当时生效的申万行业代码（6 位；前 2 位一级、前 4 位二级）。"""
    left = df[["code", "date"]].reset_index().sort_values("date", kind="stable")
    right = history.rename(columns={"start_date": "date"}).sort_values("date", kind="stable")
    merged = _asof(left, right)
    return merged.set_index("index").industry_code.reindex(df.index).fillna("").to_numpy()


# ---------------------------------------------------------------- 主函数

class _Roll:
    """在按 code 拼接的长数组上做滚动统计，并屏蔽跨股票窗口。"""

    def __init__(self, bar_no: np.ndarray):
        self.bar_no = bar_no

    def __call__(self, x: np.ndarray, window: int, how: str, lag: int = 0) -> np.ndarray:
        s = pd.Series(x)
        if lag:
            s = s.shift(lag)
        out = getattr(s.rolling(window, min_periods=window), how)().to_numpy(copy=True)
        out[self.bar_no < window - 1 + lag] = np.nan
        return out

    def lag(self, x: np.ndarray, k: int) -> np.ndarray:
        out = np.roll(np.asarray(x, dtype=float), k)
        out[self.bar_no < k] = np.nan
        return out


def _streak(flag: np.ndarray, start: np.ndarray) -> np.ndarray:
    """连续为真的计数，在每只股票起点重置。"""
    idx = np.arange(len(flag))
    last_reset = np.where(~flag, idx, np.where(start, idx - 1, -1))
    last_reset = np.maximum.accumulate(last_reset)
    return np.where(flag, idx - last_reset, 0)


def build_panel(bars: pd.DataFrame, universe: pd.DataFrame, industry: pd.DataFrame, sz_names: pd.DataFrame,
                sh_events: pd.DataFrame, delisted: pd.DataFrame) -> pd.DataFrame:
    df = bars.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    n = len(df)
    code = df.code.to_numpy()
    start = np.ones(n, dtype=bool)
    start[1:] = code[1:] != code[:-1]
    start_idx = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    bar_no = np.arange(n) - start_idx
    roll = _Roll(bar_no)

    close = df.close.to_numpy()
    prev = roll.lag(close, 1)
    pre = prev.copy()
    fh = df.fh.fillna("").to_numpy()
    ex_rows = np.flatnonzero((fh != "") & ~np.isnan(prev))
    ex_unparsed = np.zeros(n, dtype=bool)
    for i in ex_rows:
        ref = rules.ex_reference_price(prev[i], fh[i])
        if ref is None or ref <= 0:
            ex_unparsed[i] = True
        else:
            pre[i] = ref
    df["preclose"] = pre
    df["is_ex"] = fh != ""

    # 复权因子：f_t = f_{t-1} * prev_close / preclose
    ratio = np.where(np.isnan(prev), 1.0, prev / pre)
    log_adj = np.cumsum(np.log(ratio))
    log_adj -= log_adj[start_idx]
    adj = np.exp(log_adj)
    df["adj"] = adj
    aclose, ahigh, alow = close * adj, df.high.to_numpy() * adj, df.low.to_numpy() * adj

    board = df.code.map(universe.set_index("code").board)
    df["board"] = board
    df["is_st"] = st_flags(df, sz_names, sh_events, universe)
    pct = np.empty(n)
    for b in board.unique():
        m = (board == b).to_numpy()
        pct[m] = rules.limit_pct(b, df.date[m], df.is_st[m])
    df["limit_pct"] = pct

    list_date = pd.to_datetime(df.code.map(universe.set_index("code").list_date))
    age = np.where(list_date.notna(), bar_no, TRUNCATED_AGE)
    df["age"] = age
    free_days = {}
    for c, b, d in universe[["code", "board", "list_date"]].itertuples(index=False):
        free_days[c] = rules.no_limit_days(b, d) if pd.notna(d) else 0
    has_limit = age >= df.code.map(free_days).to_numpy()

    # ---- 涨跌停状态
    up = np.where(has_limit, rules.limit_up_price(pre, pct), np.nan)
    down = np.where(has_limit, rules.limit_down_price(pre, pct), np.nan)
    df["up_limit"], df["down_limit"] = up, down
    o, h, l = df.open.to_numpy(), df.high.to_numpy(), df.low.to_numpy()
    is_up = close >= up - EPS
    touched = h >= up - EPS
    df["is_up"], df["touched"] = is_up, touched
    df["broke"] = touched & ~is_up
    df["one_word"] = l >= up - EPS
    df["is_down"] = close <= down + EPS
    streak = _streak(is_up, start)
    df["boards"] = streak
    df["ret"] = close / pre - 1

    # ---- 位置与筹码
    df["pre_ret5"] = roll.lag(aclose, 1) / roll.lag(aclose, 6) - 1
    df["pre_ret20"] = roll.lag(aclose, 1) / roll.lag(aclose, 21) - 1
    df["pre_ret60"] = roll.lag(aclose, 1) / roll.lag(aclose, 61) - 1
    high60 = roll(ahigh, 60, "max", lag=1)
    high120 = roll(ahigh, 120, "max", lag=1)
    low60 = roll(alow, 60, "min", lag=1)
    df["to_high60"] = aclose / high60 - 1
    df["to_high120"] = aclose / high120 - 1
    df["pos60"] = (roll.lag(aclose, 1) - low60) / (high60 - low60)
    ma5, ma20, ma60 = (roll(aclose, w, "mean") for w in (5, 20, 60))
    df["bias20"] = aclose / ma20 - 1
    df["ma_bull"] = (ma5 > ma20) & (ma20 > ma60)
    df["ups20"] = roll(is_up.astype(float), 20, "sum", lag=1)
    df["ups60"] = roll(is_up.astype(float), 60, "sum", lag=1)
    df["fails20"] = roll(df.broke.to_numpy(dtype=float), 20, "sum", lag=1)
    df["one_word10"] = roll(df.one_word.to_numpy(dtype=float), 10, "sum", lag=1)

    # ---- 量价
    turn = df.turnover.to_numpy()
    pre_turn5, pre_turn20 = roll(turn, 5, "mean", lag=1), roll(turn, 20, "mean", lag=1)
    df["pre_turn5"] = pre_turn5
    with np.errstate(divide="ignore", invalid="ignore"):
        df["vol_ratio"] = np.where(pre_turn5 > 0, turn / pre_turn5, np.nan)
        df["shrink"] = np.where(pre_turn20 > 0, pre_turn5 / pre_turn20, np.nan)
    rng = (h - l) / pre
    df["amp"] = rng
    df["pre_amp10"] = roll(rng, 10, "mean", lag=1)
    df["open_gap"] = o / pre - 1
    df["low_ret"] = l / pre - 1
    df["body"] = (close - o) / pre
    df["amount20"] = roll(df.amount.to_numpy(), 20, "mean", lag=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["float_cap"] = np.where(turn > 0, df.amount / (turn / 100), np.nan)
    df["ex_unparsed"] = ex_unparsed

    df["industry"] = industry_asof(df, industry)
    df["sw1"] = df.industry.str[:2]
    df["sw2"] = df.industry.str[:4]

    # 退市整理期：终止上市决定与摘牌日事先公告，摘牌前 35 个自然日内不参与
    delist_date = pd.to_datetime(df.code.map(delisted.drop_duplicates("code", keep="last").set_index("code").delist_date))
    df["delisting"] = (df.date >= delist_date - pd.Timedelta(days=35)).to_numpy()
    return df


def load_panel(rebuild: bool = False) -> pd.DataFrame:
    """读取或重建面板缓存；以日线文件的修改时间判断是否过期。"""
    src, dst = store.path("daily.parquet"), store.path("panel.parquet")
    if not rebuild and dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
        return pd.read_parquet(dst)
    panel = build_panel(*(store.load(f"{n}.parquet") for n in ("daily", "universe", "industry", "sz_names", "sh_st_events", "delisted")))
    panel.to_parquet(dst, index=False)
    return panel


def overhead_supply(panel: pd.DataFrame, rows: np.ndarray, window: int = 120) -> np.ndarray:
    """套牢盘占比：过去 window 根K线换手中，成交均价高于当日收盘价的比例（旧筹码按后续换手衰减）。"""
    aclose = (panel.close * panel.adj).to_numpy()
    typical = ((panel.high + panel.low + panel.close) / 3 * panel.adj).to_numpy()
    turn = np.clip(np.nan_to_num(panel.turnover.to_numpy()) / 100, 0, 0.95)
    code = panel.code.to_numpy()
    out = np.full(len(rows), np.nan)
    for k, i in enumerate(rows):
        a = i - window
        if a < 0 or code[a] != code[i]:
            continue
        t = turn[a:i]
        survive = np.cumprod((1 - t)[::-1])[::-1]
        weight = t * np.append(survive[1:], 1.0)
        total = weight.sum()
        out[k] = weight[typical[a:i] > aclose[i]].sum() / total if total > 0 else np.nan
    return out
