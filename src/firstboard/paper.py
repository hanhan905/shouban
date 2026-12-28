"""前向纸面记账。只记录已经按冻结规则产生的信号，并用同一套 T+1 与费用口径回填。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Market, _enter, _leave
from .store import ROOT
from . import strategy as ST

CST = timezone(timedelta(hours=8))
LEDGER = ROOT / "data" / "paper_ledger.jsonl"


def beijing_now() -> datetime:
    return datetime.now(timezone.utc).astimezone(CST).replace(tzinfo=None)


def session_closed(now: datetime | None = None) -> bool:
    now = beijing_now() if now is None else now
    return (now.hour, now.minute) >= (15, 30)


def classify_session(run_date, calendar, now: datetime | None = None, today_bar: bool | None = None) -> dict:
    """判断这一天能不能记账。

    交易日以交易所日历为准。日历还没覆盖到的当天，只有行情已经出现当日K线时才视为交易日。
    周末和日历中不存在的工作日都返回 is_trading_day=false。
    """
    now = beijing_now() if now is None else now
    day = pd.Timestamp(run_date).normalize()
    cal = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize().unique().sort_values()
    known = day in set(cal)
    is_today = day.date() == now.date()
    closed = (not is_today) or session_closed(now)
    if known:
        trading = True
        reason = ""
    elif day.weekday() >= 5:
        trading = False
        reason = "周末没有新的收盘日线"
    elif len(cal) and day <= cal.max():
        trading = False
        reason = "法定节假日或交易所休市，日历中没有这一天"
    elif is_today and today_bar:
        trading = True
        reason = "" if closed else "今日尚未收盘"
    elif is_today and today_bar is False:
        trading = False
        reason = "今日行情日历没有新的收盘日线"
    else:
        trading = False
        reason = "交易日历尚未覆盖该日，且没有确认到新的收盘日线"
    can_book = bool(trading and closed and (known or bool(today_bar)))
    if trading and not closed:
        reason = "今日尚未收盘，不写入当日信号"
    return {
        "run_date": str(day.date()),
        "is_trading_day": trading,
        "session_closed": bool(trading and closed),
        "can_book": can_book,
        "reason": reason,
    }


def read_ledger(path: Path | None = None) -> list[dict]:
    path = LEDGER if path is None else Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_ledger(rows: list[dict], path: Path | None = None) -> None:
    path = LEDGER if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r["signal_date"])
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in ordered:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _row_of(panel: pd.DataFrame, code: str, date) -> int | None:
    hit = panel.index[(panel.code == code) & (panel.date == pd.Timestamp(date))]
    if len(hit) != 1:
        return None
    return int(hit[0])


def _next_bar(market: Market, row: int) -> int | None:
    nxt = row + 1
    if market.same_code(row, nxt) and market.day[nxt] == market.day[row] + 1:
        return nxt
    return None


def settle_pick(panel: pd.DataFrame, market: Market, pick: dict, signal_date, s: ST.Strategy = ST.DEFAULT) -> dict:
    """回填一只已推送标的。未到次日、未成交、仍持有、已离场分开记录。"""
    out = dict(pick)
    code = pick["code"]
    row = pick.get("row")
    if row is None:
        row = _row_of(panel, code, signal_date)
    if row is None or int(row) >= market.n or market.code[int(row)] != code:
        out["status"] = "missing_bar"
        return out
    row = int(row)
    out["row"] = row
    nxt = _next_bar(market, row)
    if nxt is None:
        # 下一交易日K线还没出现时保持待回填；若该股后面已经有更晚的K线，说明次日停牌或缺失
        later = row + 1 < market.n and market.code[row + 1] == code
        cal_next = market.day[row] + 1 < len(market.calendar)
        if later or not cal_next:
            out["status"] = "pending_entry" if not cal_next else "unfilled"
            out["fill_note"] = "次日没有可交易K线" if cal_next else "次日行情尚未收盘"
        else:
            out["status"] = "pending_entry"
            out["fill_note"] = "次日行情尚未收盘"
        return out

    adj_ratio = market.adj[nxt] / market.adj[row]
    out["next_open_ret"] = float(market.open[nxt] / (market.close[row] * market.adj[row] / market.adj[nxt]) - 1)
    out["next_close_ret"] = float(market.close[nxt] * market.adj[nxt] / (market.close[row] * market.adj[row]) - 1)
    out["next_date"] = str(pd.Timestamp(market.date[nxt]).date())

    got = _enter(market, row, s.entry)
    if got is None:
        out["status"] = "unfilled"
        out["fill_note"] = "未满足冻结的 T+1 买入条件，或一字涨停无法买入"
        out["net"] = None
        return out
    buy_row, buy = got
    out["buy_date"] = str(pd.Timestamp(market.date[buy_row]).date())
    out["buy"] = float(buy)
    left = _leave(market, buy_row, buy, s.exit)
    if left is None:
        out["status"] = "open"
        out["fill_note"] = "已按冻结规则买入，持有期尚未结束"
        return out
    sell_row, sell, why = left
    gross = sell * market.adj[sell_row] / (buy * market.adj[buy_row]) - 1
    out["status"] = "closed"
    out["sell_date"] = str(pd.Timestamp(market.date[sell_row]).date())
    out["sell"] = float(sell)
    out["hold_days"] = int(market.day[sell_row] - market.day[buy_row])
    out["gross"] = float(gross)
    out["net"] = float(s.costs.net(gross, market.date[sell_row]))
    out["exit_reason"] = why
    out["fill_note"] = ""
    return out


def backfill(rows: list[dict], panel: pd.DataFrame, market: Market, s: ST.Strategy = ST.DEFAULT) -> list[dict]:
    updated = []
    for rec in rows:
        picks = rec.get("picks") or []
        if not picks:
            rec = dict(rec)
            rec["settled"] = True
            updated.append(rec)
            continue
        new_picks = []
        for pick in picks:
            if pick.get("status") in {"closed", "unfilled"}:
                new_picks.append(pick)
            else:
                new_picks.append(settle_pick(panel, market, pick, rec["signal_date"], s))
        rec = dict(rec)
        rec["picks"] = new_picks
        rec["settled"] = all(p.get("status") in {"closed", "unfilled", "missing_bar"} for p in new_picks)
        updated.append(rec)
    return updated


def upsert_signal(rows: list[dict], record: dict) -> tuple[list[dict], bool]:
    """同一信号日只保留一条。已存在时不改写当日结论，只允许后续回填更新 picks。"""
    day = record["signal_date"]
    for i, old in enumerate(rows):
        if old.get("signal_date") == day:
            return rows, False
    rows = list(rows) + [record]
    return rows, True


def signal_record(screen: dict, recorded_at: str | None = None) -> dict:
    picks = []
    for p in screen.get("picks") or []:
        picks.append({
            "code": p["code"],
            "name": p.get("name"),
            "score": p.get("score"),
            "close": p.get("close"),
            "row": p.get("row"),
            "groups": p.get("groups"),
            "status": "pending_entry",
        })
    market = screen.get("market") or {}
    return {
        "signal_date": screen["date"],
        "recorded_at": recorded_at or beijing_now().isoformat(timespec="seconds"),
        "market_score": screen.get("market_score"),
        "n_up": market.get("n_up"),
        "n_broke": market.get("n_broke"),
        "n_down": market.get("n_down"),
        "max_board": market.get("max_board"),
        "candidates": screen.get("candidates"),
        "best_score": screen.get("best_score"),
        "action": screen.get("action"),
        "cash_reasons": screen.get("cash_reasons") or [],
        "picks": picks,
        "settled": not picks,
    }


def recent_status(rows: list[dict], limit: int = 5) -> list[dict]:
    return sorted(rows, key=lambda r: r["signal_date"])[-limit:]
