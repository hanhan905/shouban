"""绩效指标。单笔统计以「一次出手」为单位，显著性按信号日聚类。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def trade_stats(trades: pd.DataFrame, col: str = "net") -> dict:
    r = trades[col]
    if r.empty:
        return dict(n=0, days=0, win=np.nan, mean=np.nan, median=np.nan, avg_win=np.nan, avg_loss=np.nan, pl=np.nan,
                    pf=np.nan, best=np.nan, worst=np.nan, hold=np.nan, t=np.nan)
    win, loss = r[r > 0], r[r <= 0]
    daily = r.groupby(trades.signal_date).mean()
    t = daily.mean() / daily.std() * np.sqrt(len(daily)) if len(daily) > 2 else np.nan
    return dict(
        n=len(r), days=len(daily), win=(r > 0).mean(), mean=r.mean(), median=r.median(),
        avg_win=win.mean(), avg_loss=loss.mean(), pl=win.mean() / -loss.mean() if len(loss) and len(win) else np.nan,
        pf=win.sum() / -loss.sum() if loss.sum() < 0 else np.nan,
        best=r.max(), worst=r.min(), hold=trades.hold_days.mean(), t=t,
    )


def bootstrap_ci(trades: pd.DataFrame, col: str = "net", n: int = 5000, seed: int = 7) -> dict:
    """按信号日整体重抽样的 95% 置信区间（同日多笔高度相关，不能按笔独立抽样）。"""
    groups = [g[col].to_numpy() for _, g in trades.groupby("signal_date")]
    if len(groups) < 5:
        return dict(win=(np.nan, np.nan), mean=(np.nan, np.nan), p_mean_le0=np.nan)
    rng = np.random.default_rng(seed)
    size = np.array([len(g) for g in groups])
    total = np.array([g.sum() for g in groups])
    wins = np.array([(g > 0).sum() for g in groups])
    idx = rng.integers(0, len(groups), (n, len(groups)))
    cnt = size[idx].sum(axis=1)
    mean, win = total[idx].sum(axis=1) / cnt, wins[idx].sum(axis=1) / cnt
    q = lambda v: tuple(np.quantile(v, [0.025, 0.975]))
    return dict(win=q(win), mean=q(mean), p_mean_le0=float((mean <= 0).mean()))


def curve_stats(curve: pd.DataFrame) -> dict:
    nav = curve.nav
    r = nav.pct_change().fillna(nav.iloc[0] - 1)
    years = len(nav) / 244
    downside = np.sqrt((r.clip(upper=0) ** 2).mean())
    dd = nav / nav.cummax().clip(lower=1.0) - 1
    return dict(
        total=nav.iloc[-1] - 1, annual=nav.iloc[-1] ** (1 / years) - 1,
        sharpe=r.mean() / r.std() * np.sqrt(244) if r.std() > 0 else np.nan,
        sortino=r.mean() / downside * np.sqrt(244) if downside > 0 else np.nan,
        maxdd=dd.min(), exposure=curve.exposure.mean(), turnover=curve.turnover.sum() / years,
        flat_days=(curve.exposure < 1e-9).mean(),
    )
