import pandas as pd

from firstboard.engine import Costs, Entry, Exit, Market, simulate
from conftest import make_panel


def _bar(code, date, o, h, l, c, up, down):
    return dict(code=code, date=date, open=o, high=h, low=l, close=c, up_limit=up, down_limit=down)


def test_one_word_limit_cannot_be_bought_on_signal_day():
    panel = make_panel([
        _bar("000001", "2024-01-02", 10, 10, 10, 10, 11, 9),
        _bar("000001", "2024-01-03", 11, 11, 11, 11, 11, 9),  # 一字涨停
        _bar("000001", "2024-01-04", 11, 11.2, 10.8, 11, 12.1, 9.9),
    ])
    trades = simulate(Market(panel), [1], Entry("board", -0.2, 0.2), Exit(None, None, 1, "close", False))
    assert trades.empty


def test_next_open_at_limit_is_not_filled():
    panel = make_panel([
        _bar("000001", "2024-01-02", 9.5, 10, 9.4, 10, 10, 8.2),
        _bar("000001", "2024-01-03", 11, 11, 10.6, 10.8, 11, 9),  # 开盘涨停
        _bar("000001", "2024-01-04", 10.8, 11, 10.5, 10.7, 11.88, 9.72),
    ])
    m = Market(panel)
    assert simulate(m, [0], Entry("open", -0.2, 0.2), Exit(None, None, 1, "close", False)).empty
    assert simulate(m, [0], Entry("dip", -0.2, 0.2, 0.0), Exit(None, None, 1, "close", False)).empty


def test_t_plus_one_cannot_sell_on_buy_day():
    # T 收盘信号，T+1 买入；T+1 盘中已跌破止损，但当天不能卖，只能 T+2 卖。
    panel = make_panel([
        _bar("000001", "2024-01-02", 9.2, 10, 9.1, 10, 10, 8.2),
        _bar("000001", "2024-01-03", 10, 10.2, 8.5, 9.0, 11, 9),
        _bar("000001", "2024-01-04", 9.0, 9.2, 8.8, 9.1, 9.9, 8.1),
    ])
    trades = simulate(Market(panel), [0], Entry("open", -0.2, 0.2), Exit(0.05, None, 1, "close", False))
    assert len(trades) == 1
    assert trades.iloc[0].buy_date == pd.Timestamp("2024-01-03")
    assert trades.iloc[0].sell_date == pd.Timestamp("2024-01-04")
    assert trades.iloc[0].hold_days == 1


def test_dip_requires_trade_strictly_below_limit_price():
    panel = make_panel([
        _bar("000001", "2024-01-02", 9.2, 10, 9.1, 10, 10, 8.2),
        _bar("000001", "2024-01-03", 10.2, 10.4, 10.0, 10.1, 11, 9),  # 最低价刚好等于收盘价
        _bar("000001", "2024-01-04", 10.1, 10.3, 10.0, 10.2, 11.11, 9.09),
    ])
    trades = simulate(Market(panel), [0], Entry("dip", -0.05, 0.05, 0.0), Exit(None, None, 1, "close", False))
    assert trades.empty


def test_same_bar_stop_beats_take_profit():
    panel = make_panel([
        _bar("000001", "2024-01-02", 9.2, 10, 9.1, 10, 10, 8.2),
        _bar("000001", "2024-01-03", 10, 10.1, 9.9, 10, 11, 9),
        _bar("000001", "2024-01-04", 10, 10.8, 8.8, 10.2, 11, 9),  # 同时越过 +5% 与 -10%
    ])
    trades = simulate(Market(panel), [0], Entry("open", -0.2, 0.2), Exit(0.10, 0.05, 5, "close", False))
    assert trades.iloc[0].reason == "止损"
    assert abs(trades.iloc[0].sell - 9.0) < 1e-9


def test_limit_down_one_word_cannot_sell():
    panel = make_panel([
        _bar("000001", "2024-01-02", 9.2, 10, 9.1, 10, 10, 8.2),
        _bar("000001", "2024-01-03", 10, 10.1, 9.9, 10, 11, 9),
        _bar("000001", "2024-01-04", 9, 9, 9, 9, 11, 9),  # 一字跌停
        _bar("000001", "2024-01-05", 8.8, 9.0, 8.6, 8.9, 9.9, 8.1),
    ])
    trades = simulate(Market(panel), [0], Entry("open", -0.2, 0.2), Exit(None, None, 1, "close", False))
    assert trades.iloc[0].sell_date == pd.Timestamp("2024-01-05")
