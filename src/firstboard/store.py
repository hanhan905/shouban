"""本地缓存：股票池、日线、指数、行业、ST 事件。"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import sources
from .rules import BSE, board_of, market_prefix

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
INDEX_SYMBOLS = {"sh000001": "上证指数", "sz399106": "深证综指", "sh000852": "中证1000"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def path(name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / name


# ---------------------------------------------------------------- 元数据

def refresh_meta() -> pd.DataFrame:
    """重建元数据。股票池 = 现存 + 已退市 + 历史上出现过的全部代码（并集）。"""
    current = sources.sina_a_share_list()
    _log(f"新浪现存 A 股 {len(current)}")
    industry = sources.sw_industry_history()
    industry.to_parquet(path("industry.parquet"), index=False)
    _log(f"申万行业历史 {industry.code.nunique()} 只")
    names = sources.sz_name_changes()
    names.to_parquet(path("sz_names.parquet"), index=False)
    listed, delisted = sources.listed_and_delisted()
    delisted.to_parquet(path("delisted.parquet"), index=False)
    st = sources.cninfo_sh_st_events()
    st.to_parquet(path("sh_st_events.parquet"), index=False)
    _log(f"沪市 ST 事件 {len(st)}，深市更名 {len(names)}")

    codes = set(current.code) | set(industry.code) | set(names.code) | set(listed.code) | set(delisted.code)
    uni = pd.DataFrame({"code": sorted(codes)})
    uni["board"] = uni.code.map(board_of)
    uni = uni[uni.board.notna() & (uni.board != BSE)].copy()
    uni["name"] = uni.code.map(current.set_index("code").name)
    uni["listed_now"] = uni.code.isin(current.code)
    old = names.sort_values("date").drop_duplicates("code", keep="last").set_index("code").name_after
    uni["name"] = uni.name.fillna(uni.code.map(old)).fillna(
        uni.code.map(delisted.drop_duplicates("code").set_index("code").name)
    ).fillna("")
    uni.to_parquet(path("universe.parquet"), index=False)
    _log(f"股票池 {len(uni)}（现存 {uni.listed_now.sum()}，退市 {(~uni.listed_now).sum()}）")
    return uni


def load(name: str) -> pd.DataFrame:
    p = path(name)
    if not p.exists():
        raise FileNotFoundError(f"缺少缓存 {p}，请先运行 python scripts/fetch_data.py")
    return pd.read_parquet(p)


# ---------------------------------------------------------------- 日线

def _fetch_one(code: str, count: int) -> tuple[pd.DataFrame, str]:
    symbol = market_prefix(code) + code
    try:
        return sources.tencent_daily(symbol, count), "tencent"
    except (sources.SourceError, ValueError, KeyError):
        return sources.sina_daily(symbol, min(count, 1023)), "sina"


def _fetch_many(codes: list[str], count: int, workers: int) -> tuple[pd.DataFrame, dict]:
    parts, stats = [], {"tencent": 0, "sina": 0, "empty": 0, "failed": []}
    with ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(_fetch_one, c, count): c for c in codes}
        for i, f in enumerate(as_completed(futures), 1):
            code = futures[f]
            try:
                df, src = f.result()
            except Exception as e:
                stats["failed"].append(code)
                _log(f"失败 {code}: {e!r}"[:160])
                continue
            stats[src] += 1
            if df.empty:
                stats["empty"] += 1
                continue
            parts.append(df.assign(code=code, src=src))
            if i % 500 == 0:
                _log(f"日线 {i}/{len(codes)}")
    bars = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return bars, stats


def _finalize(bars: pd.DataFrame) -> pd.DataFrame:
    bars = bars[(bars.date <= sources.last_completed_date()) & (bars.volume > 0)]
    return bars.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)


def download_all(workers: int = 6, start: str = "2018-09-01") -> dict:
    uni = load("universe.parquet")
    bars, stats = _fetch_many(uni.code.tolist(), 2000, workers)
    first = bars.groupby("code").date.min()
    counts = bars.groupby("code").size()
    # 返回条数未达到 2000 上限时，首根K线就是上市首日
    list_date = first.where(counts < 2000)
    uni["first_bar"] = uni.code.map(first)
    uni["list_date"] = uni.code.map(list_date)
    uni.to_parquet(path("universe.parquet"), index=False)
    bars = _finalize(bars[bars.date >= start])
    bars.to_parquet(path("daily.parquet"), index=False)
    refresh_index()
    stats["rows"] = len(bars)
    stats["codes"] = int(bars.code.nunique())
    stats["range"] = [str(bars.date.min().date()), str(bars.date.max().date())]
    path("fetch_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    _log(json.dumps({k: v for k, v in stats.items()}, ensure_ascii=False))
    return stats


def refresh_index() -> None:
    parts = [sources.tencent_daily(s, 2000).assign(code=s) for s in INDEX_SYMBOLS]
    idx = pd.concat(parts, ignore_index=True)
    idx = idx[idx.date <= sources.last_completed_date()]
    idx.drop(columns="fh").to_parquet(path("index.parquet"), index=False)


def update_incremental(workers: int = 6) -> pd.Timestamp:
    """把缓存补到最近一个已收盘交易日，返回该日期。

    只差一天时用批量快照（秒级）；差多天时逐只补K线尾部。
    """
    bars = load("daily.parquet")
    refresh_index()
    calendar = load("index.parquet").query("code == 'sh000001'").date.sort_values()
    have, latest = bars.date.max(), calendar.max()
    missing = calendar[calendar > have]
    if missing.empty:
        return latest
    _log(f"缓存截至 {have.date()}，需补 {len(missing)} 个交易日至 {latest.date()}")
    uni = load("universe.parquet")
    current = sources.sina_a_share_list()
    current = current[current.code.map(board_of).notna() & (current.code.map(board_of) != BSE)]
    new = current[~current.code.isin(uni.code)]
    if len(new):
        add = new.assign(board=new.code.map(board_of), listed_now=True, first_bar=latest, list_date=latest)
        uni = pd.concat([uni, add], ignore_index=True)
    names = current.set_index("code").name
    uni["name"] = uni.code.map(names).fillna(uni.name)
    uni["listed_now"] = uni.code.isin(current.code)

    done = False
    if len(missing) == 1:
        q = sources.tencent_quotes(sources.universe_symbols(current.code))
        q = q[(q.date == latest) & (q.volume > 0)]
        if len(q) > 0.9 * bars[bars.date == have].code.nunique():
            last_close = bars.sort_values("date").groupby("code").close.last()
            prev = q.code.map(last_close)
            changed = prev.notna() & ((q.preclose - prev).abs() > 0.004)
            q["fh"] = [f"Q:{p}" if c else "" for p, c in zip(q.preclose, changed)]
            q["src"] = "tencent_quote"
            bars = pd.concat([bars, q[bars.columns.tolist()]], ignore_index=True)
            done = True
    if not done:
        tail, stats = _fetch_many(current.code.tolist(), len(missing) + 5, workers)
        if stats["failed"]:
            _log(f"未补齐 {len(stats['failed'])} 只: {stats['failed'][:10]}")
        bars = pd.concat([bars, tail[tail.date > have]], ignore_index=True)
    uni.to_parquet(path("universe.parquet"), index=False)
    _finalize(bars).to_parquet(path("daily.parquet"), index=False)
    return latest
