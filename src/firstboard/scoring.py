"""打分引擎：线性打分卡（岭回归系数 × 因子在样本内分布中的百分位）。

- 每个因子先换算为样本内百分位（对极端值稳健），再乘以权重相加，贡献可逐项解释。
- 情绪分 = 市场类因子贡献之和，换算为「样本内交易日」中的百分位 ×100。
- 综合分 = 全部因子贡献之和，换算为「样本内首板候选」中的百分位 ×100。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS: dict[str, dict[str, str]] = {
    "市场情绪": {
        "mkt_up_premium_close_ma5": "昨日涨停溢价(5日均)",
        "mkt_adv_ratio": "上涨家数占比",
        "mkt_first_intraday": "昨日首板今日承接",
        "mkt_median_ret": "全市场涨幅中位数",
        "mkt_zz1000_ret": "中证1000当日涨幅",
        "mkt_sh_bias20": "上证偏离20日线",
        "mkt_broke_rate": "炸板率",
        "mkt_promote_rate_ma3": "连板晋级率(3日均)",
        "mkt_n_up": "涨停家数",
        "mkt_n_down": "跌停家数",
        "mkt_max_board": "最高连板",
        "mkt_amount_ratio": "成交额/20日均额",
    },
    "板块共振": {
        "sec_ret": "行业涨幅中位数",
        "sec_others": "同业其他涨停数",
        "sec_ups_prev2": "行业前两日涨停数",
        "sec_up_ratio": "行业涨停占比",
        "sec_maxboard": "行业最高板",
    },
    "位置筹码": {
        "pre_ret5": "启动前5日涨幅",
        "pre_ret20": "启动前20日涨幅",
        "pre_ret60": "启动前60日涨幅",
        "bias20": "偏离20日线",
        "to_high60": "距60日高点",
        "overhead": "上方套牢盘占比",
        "ups20": "近20日涨停次数",
        "fails20": "近20日炸板次数",
    },
    "量价封板": {
        "turnover": "当日换手率",
        "vol_ratio": "量比(对5日)",
        "shrink": "启动前缩量(5/20日)",
        "pre_amp10": "启动前10日振幅",
        "dip": "当日最深回撤",
        "gap": "当日开盘涨幅",
        "log_cap": "流通市值",
        "wide": "20%涨跌幅品种",
    },
}
FEATURES = [f for g in GROUPS.values() for f in g]
MARKET = list(GROUPS["市场情绪"])
LABELS = {f: label for g in GROUPS.values() for f, label in g.items()}
GRID = 200


def _percentile(x: pd.Series, grid: np.ndarray) -> np.ndarray:
    """样本内百分位（并列取中点），缺失值取中位 0.5。返回值已减 0.5。"""
    v = x.to_numpy(dtype=float)
    pct = (np.searchsorted(grid, v, "left") + np.searchsorted(grid, v, "right")) / 2 / len(grid)
    return np.where(np.isnan(v), 0.5, pct) - 0.5


def fit(cands: pd.DataFrame, target: pd.Series, sentiment: pd.DataFrame, ridge: float = 0.01,
        features: list[str] = FEATURES) -> dict:
    """拟合打分卡。target 为每个候选按策略交易规则得到的扣费收益（未成交为 NaN）。

    每日总权重按 sqrt(候选数) 计，避免涨停潮的少数日子主导系数。
    """
    ok = target.notna().to_numpy()
    c, y = cands[ok], target[ok].to_numpy()
    w = 1 / np.sqrt(c.groupby("date").date.transform("size").to_numpy())
    grids = {f: np.quantile(c[f].dropna().to_numpy(dtype=float), np.linspace(0, 1, GRID + 1)) for f in features}
    x = np.column_stack([_percentile(c[f], grids[f]) for f in features])
    mu, xm = np.average(y, weights=w), np.average(x, axis=0, weights=w)
    xc = x - xm
    beta = np.linalg.solve((xc * w[:, None]).T @ xc + ridge * w.sum() * np.eye(len(features)), (xc * w[:, None]).T @ (y - mu))
    model = {
        "features": list(features),
        "weights": [float(b) for b in beta],
        "grids": {f: [float(v) for v in g] for f, g in grids.items()},
        "fit_range": [str(c.date.min().date()), str(c.date.max().date())],
        "fit_rows": int(len(c)),
    }
    probs = np.linspace(0, 1, 1001)
    model["score_grid"] = [float(v) for v in np.quantile(x @ beta, probs)]
    days = sentiment[sentiment.index.isin(c.date.unique())]
    raw = _market_raw(model, days)
    model["market_grid"] = [float(v) for v in np.quantile(raw, probs)] if raw is not None else None
    return model


def _market_raw(model: dict, sentiment: pd.DataFrame) -> np.ndarray | None:
    used = [f for f in model["features"] if f in MARKET]
    if not used:
        return None
    w = dict(zip(model["features"], model["weights"]))
    return sum(w[f] * _percentile(sentiment[f.removeprefix("mkt_")], np.array(model["grids"][f])) for f in used)


def _to_score(raw: np.ndarray, grid: list[float]) -> np.ndarray:
    return np.round(100 * np.searchsorted(np.array(grid), raw, "left") / len(grid), 1)


def market_score(model: dict, sentiment: pd.DataFrame) -> pd.Series:
    """每个交易日的情绪分（0~100）。任一市场因子缺失（历史不足）的日期返回 NaN。"""
    raw = _market_raw(model, sentiment)
    if raw is None:
        return pd.Series(100.0, sentiment.index)
    missing = sentiment[[f.removeprefix("mkt_") for f in model["features"] if f in MARKET]].isna().any(axis=1)
    return pd.Series(_to_score(raw, model["market_grid"]), sentiment.index).mask(missing)


def contributions(model: dict, cands: pd.DataFrame) -> pd.DataFrame:
    """逐因子贡献（单位：预期单笔收益的百分点，相对样本内平均）。"""
    return pd.DataFrame(
        {f: 100 * w * _percentile(cands[f], np.array(model["grids"][f])) for f, w in zip(model["features"], model["weights"])},
        index=cands.index,
    )


def score(model: dict, cands: pd.DataFrame) -> pd.DataFrame:
    """返回综合分与各组贡献。"""
    parts = contributions(model, cands)
    out = pd.DataFrame({"score": _to_score(parts.sum(axis=1).to_numpy() / 100, model["score_grid"])}, index=cands.index)
    for g, fs in GROUPS.items():
        used = [f for f in fs if f in parts]
        out[g] = parts[used].sum(axis=1) if used else 0.0
    out["raw"] = parts.sum(axis=1)
    return out


def save(model: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, ensure_ascii=False, indent=1))


def load(path: Path) -> dict:
    return json.loads(path.read_text())
