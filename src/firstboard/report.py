"""回测结果的表格、图表与 Markdown 报告。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import bootstrap_ci, curve_stats, trade_stats

plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def pct(x, digits=2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * x:.{digits}f}%"


def num(x, digits=2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}"


def segment_row(name: str, trades: pd.DataFrame, curve: pd.DataFrame, signal_days: int, calendar_days: int) -> dict:
    net, gross = trade_stats(trades, "net"), trade_stats(trades, "gross")
    ci = bootstrap_ci(trades, "net")
    cs = curve_stats(curve) if len(curve) else {}
    flat = 1 - net["days"] / calendar_days if calendar_days else np.nan
    return {
        "segment": name,
        "trades": net["n"],
        "signal_days": net["days"],
        "flat_signal_days": flat,
        "win_net": net["win"],
        "win_gross": gross["win"],
        "mean_net": net["mean"],
        "mean_gross": gross["mean"],
        "median_net": net["median"],
        "pl_net": net["pl"],
        "pf_net": net["pf"],
        "t_net": net["t"],
        "hold": net["hold"],
        "ci_mean": ci["mean"],
        "ci_win": ci["win"],
        "p_mean_le0": ci["p_mean_le0"],
        "annual": cs.get("annual"),
        "sharpe": cs.get("sharpe"),
        "sortino": cs.get("sortino"),
        "maxdd": cs.get("maxdd"),
        "exposure": cs.get("exposure"),
        "turnover": cs.get("turnover"),
        "flat_book": cs.get("flat_days"),
        "total": cs.get("total"),
        "calendar_days": calendar_days,
        "candidate_signal_days": signal_days,
    }


def yearly_table(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for year, g in trades.groupby(trades.signal_date.dt.year):
        s = trade_stats(g, "net")
        rows.append({"year": int(year), "trades": s["n"], "days": s["days"], "win": s["win"],
                     "mean_net": s["mean"], "mean_gross": trade_stats(g, "gross")["mean"], "pl": s["pl"]})
    return pd.DataFrame(rows)


def plot_equity(curves: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for name, curve in curves.items():
        ax.plot(curve.index, curve.nav, label=name, linewidth=1.4)
    ax.set_title("组合净值（每笔不超过当时权益的 1/3，扣费后）")
    ax.set_ylabel("净值")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_returns(trades: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    if len(trades):
        ax.hist(trades.net * 100, bins=30, color="#3b6ea5", alpha=0.85)
        ax.axvline(0, color="#444", linewidth=1)
        ax.axvline(trades.net.mean() * 100, color="#c0392b", linewidth=1.2, label="均值")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel("单笔净收益（%）")
    ax.set_ylabel("笔数")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_flat(daily_flags: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    monthly = daily_flags.groupby(daily_flags.index.to_period("M")).mean()
    ax.bar(monthly.index.astype(str), monthly.values, color="#6b8f71")
    ax.set_title("每月空仓信号日占比（当日无出手）")
    ax.set_ylabel("空仓占比")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def md_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    head = "| " + " | ".join(title for _, title in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row[key]) for key, _ in columns) + " |")
    return "\n".join([head, sep, *body])
