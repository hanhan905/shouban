"""A 股交易制度：涨跌幅比例、涨跌停价、除权参考价。

所有函数同时支持标量与 numpy 数组。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

CHINEXT_REFORM = pd.Timestamp("2020-08-24")
MAIN_REGISTRATION = pd.Timestamp("2023-04-10")
MAIN_ST_10PCT = pd.Timestamp("2026-07-06")

MAIN, CHINEXT, STAR, BSE = "main", "chinext", "star", "bse"


def board_of(code: str) -> str | None:
    """六位代码 -> 板块；B 股、基金等返回 None。"""
    if code.startswith(("688", "689")):
        return STAR
    if code.startswith(("300", "301", "302")):
        return CHINEXT
    if code.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        return MAIN
    if code.startswith(("43", "83", "87", "88", "92")):
        return BSE
    return None


def market_prefix(code: str) -> str:
    board = board_of(code)
    if board == BSE:
        return "bj"
    return "sh" if code.startswith("6") else "sz"


def limit_pct(board: str, date, is_st=False):
    """涨跌幅比例。date / is_st 可为数组。"""
    date = np.asarray(pd.to_datetime(date), dtype="datetime64[ns]")
    is_st = np.asarray(is_st, dtype=bool)
    if board == STAR:
        out = np.full(date.shape, 0.20)
    elif board == BSE:
        out = np.full(date.shape, 0.30)
    elif board == CHINEXT:
        reformed = date >= np.datetime64(CHINEXT_REFORM)
        out = np.where(reformed, 0.20, np.where(is_st, 0.05, 0.10))
    elif board == MAIN:
        st_wide = date >= np.datetime64(MAIN_ST_10PCT)
        out = np.where(is_st & ~st_wide, 0.05, 0.10)
    else:
        raise ValueError(f"unknown board {board!r}")
    return float(out) if out.ndim == 0 else out


def no_limit_days(board: str, list_date) -> int:
    """上市初期不设常规涨跌幅的交易日数。"""
    list_date = pd.Timestamp(list_date)
    if board == STAR:
        return 5
    if board == CHINEXT and list_date >= CHINEXT_REFORM:
        return 5
    if board == MAIN and list_date >= MAIN_REGISTRATION:
        return 5
    return 1


def round_price(x):
    """四舍五入到分。1e-6 用来抵消二进制浮点误差（如 1.005*100=100.49999）。"""
    return np.floor(np.asarray(x, dtype=float) * 100 + 0.5 + 1e-6) / 100


def limit_up_price(preclose, pct):
    return round_price(np.asarray(preclose, dtype=float) * (1 + np.asarray(pct)))


def limit_down_price(preclose, pct):
    return round_price(np.asarray(preclose, dtype=float) * (1 - np.asarray(pct)))


_CASH = re.compile(r"10派([\d.]+)元")
_SHARE = re.compile(r"10(?:送|转|转增)([\d.]+)股")
_RIGHTS = re.compile(r"10配([\d.]+)股")
_RIGHTS_PRICE = re.compile(r"配股?价(?:格)?[:：]?([\d.]+)")


def ex_reference_price(prev_close: float, fh: str) -> float | None:
    """根据分红送转文本计算除权除息参考价；无法解析返回 None。

    "Q:12.34" 表示该参考价直接来自行情快照的「昨收」。
    """
    if fh.startswith("Q:"):
        return float(fh[2:])
    cash = sum(float(v) for v in _CASH.findall(fh)) / 10
    share = sum(float(v) for v in _SHARE.findall(fh)) / 10
    rights = sum(float(v) for v in _RIGHTS.findall(fh)) / 10
    if cash == 0 and share == 0 and rights == 0:
        return None
    rights_price = 0.0
    if rights:
        m = _RIGHTS_PRICE.search(fh)
        if not m:
            return None
        rights_price = float(m.group(1))
    return float(round_price((prev_close - cash + rights * rights_price) / (1 + share + rights)))
