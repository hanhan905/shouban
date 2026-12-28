import json
from datetime import datetime

import pandas as pd

from firstboard import paper
from firstboard.engine import Market
from conftest import make_panel


def test_weekend_and_holiday_are_not_trading_days():
    cal = pd.to_datetime(["2026-12-24", "2026-12-25"])
    weekend = paper.classify_session("2026-12-27", cal, now=datetime(2026, 12, 27, 16, 0))
    assert weekend["is_trading_day"] is False
    assert weekend["can_book"] is False
    holiday = paper.classify_session("2026-12-24", pd.to_datetime(["2026-12-23", "2026-12-25"]),
                                     now=datetime(2026, 12, 24, 16, 0))
    assert holiday["is_trading_day"] is False
    assert "休市" in holiday["reason"]


def test_open_session_does_not_book():
    cal = pd.to_datetime(["2026-12-25", "2026-12-28"])
    got = paper.classify_session("2026-12-28", cal, now=datetime(2026, 12, 28, 11, 0), today_bar=True)
    assert got["is_trading_day"] is True
    assert got["session_closed"] is False
    assert got["can_book"] is False


def test_ledger_upsert_is_idempotent(tmp_path):
    path = tmp_path / "paper_ledger.jsonl"
    rec = paper.signal_record({
        "date": "2026-12-25",
        "market_score": 59.4,
        "candidates": 17,
        "best_score": 76.3,
        "action": "空仓",
        "cash_reasons": ["情绪不足"],
        "picks": [],
        "market": {"n_up": 24, "n_broke": 21, "n_down": 67, "max_board": 4},
    }, recorded_at="2026-12-25T16:00:00")
    rows, first = paper.upsert_signal([], rec)
    rows, second = paper.upsert_signal(rows, rec)
    paper.write_ledger(rows, path)
    paper.write_ledger(paper.read_ledger(path), path)
    saved = paper.read_ledger(path)
    assert first is True and second is False
    assert len(saved) == 1
    assert saved[0]["signal_date"] == "2026-12-25"
    assert path.read_text(encoding="utf-8").count("\n") == 1


def _hold_panel():
    rows = []
    # 信号日涨停收盘 11，次日低开后最低价低于 11，随后两日走到止盈
    specs = [
        ("2026-01-05", 10.0, 11.0, 10.0, 11.0, 11.0),
        ("2026-01-06", 10.6, 10.8, 10.4, 10.7, 12.1),
        ("2026-01-07", 10.7, 11.4, 10.6, 11.3, 12.1),
        ("2026-01-08", 11.3, 11.5, 11.2, 11.4, 12.43),
    ]
    for date, o, h, l, c, up in specs:
        rows.append(dict(code="000001", date=date, open=o, high=h, low=l, close=c,
                         up_limit=up, down_limit=round(up / 1.1 * 0.9, 2), preclose=None))
    panel = make_panel(rows)
    panel.loc[0, "preclose"] = 10.0
    return panel


def test_backfill_uses_frozen_costs_and_is_stable():
    panel = _hold_panel()
    market = Market(panel)
    pick = {"code": "000001", "name": "测试", "score": 96, "row": 0, "status": "pending_entry"}
    settled = paper.settle_pick(panel, market, pick, "2026-01-05")
    assert settled["status"] == "closed"
    assert settled["buy_date"] == "2026-01-06"
    assert settled["net"] is not None
    again = paper.settle_pick(panel, market, settled, "2026-01-05")
    assert again["net"] == settled["net"]
    ledger = [{"signal_date": "2026-01-05", "action": "出手", "picks": [settled], "settled": True}]
    filled = paper.backfill(ledger, panel, market)
    assert filled[0]["picks"][0]["net"] == settled["net"]
