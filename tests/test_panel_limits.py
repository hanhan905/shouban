import pandas as pd

from firstboard.panel import build_panel


def test_one_word_and_first_board_flags():
    dates = pd.bdate_range("2024-01-02", periods=3)
    bars = pd.DataFrame([
        dict(code="000001", date=dates[0], open=10, high=10, low=10, close=10, volume=1e6, amount=1e7, turnover=1, fh=""),
        dict(code="000001", date=dates[1], open=11, high=11, low=11, close=11, volume=1e5, amount=1.1e6, turnover=0.2, fh=""),
        dict(code="000001", date=dates[2], open=11.2, high=12.1, low=11.1, close=12.1, volume=2e6, amount=2.3e7, turnover=3, fh=""),
    ])
    universe = pd.DataFrame([{"code": "000001", "board": "main", "name": "平安", "listed_now": True,
                              "list_date": pd.Timestamp("2010-01-01")}])
    industry = pd.DataFrame([{"code": "000001", "start_date": pd.Timestamp("2010-01-01"), "industry_code": "480101"}])
    empty_sz = pd.DataFrame(columns=["date", "code", "name_now", "name_before", "name_after"])
    empty_sh = pd.DataFrame(columns=["code", "date", "title", "kind"])
    empty_dl = pd.DataFrame(columns=["code", "name", "list_date", "delist_date"])
    panel = build_panel(bars, universe, industry, empty_sz, empty_sh, empty_dl)
    day = panel.iloc[1]
    assert bool(day.is_up) and bool(day.one_word)
    assert day.up_limit == 11.0
    assert panel.iloc[2].boards == 2
    assert not bool(panel.iloc[2].one_word)
