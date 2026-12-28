"""截断未来数据后，信号日的特征与候选必须完全一致。"""
import numpy as np
import pandas as pd

from firstboard.factors import first_board_candidates
from firstboard.panel import build_panel
from firstboard.sentiment import build_sentiment


def _bars():
    dates = pd.bdate_range("2023-01-02", periods=160)
    rows = []
    rng = np.random.default_rng(3)
    for i, code in enumerate(["000001", "000002", "600000", "600001"]):
        price = 10 + i
        for d in dates:
            shock = float(rng.normal(0, 0.01))
            o = price
            c = max(2.0, price * (1 + shock))
            h, l = max(o, c) * 1.01, min(o, c) * 0.99
            rows.append(dict(code=code, date=d, open=o, high=h, low=l, close=c,
                             volume=8e6, amount=8e7, turnover=2.0, fh="", src="test"))
            price = c
    # 让 000001 在倒数第 5 个交易日走出一个可识别的涨停，便于比较候选集合
    df = pd.DataFrame(rows)
    return df, dates


def _meta(codes):
    universe = pd.DataFrame({
        "code": codes, "board": "main", "name": codes, "listed_now": True,
        "list_date": pd.Timestamp("2010-01-01"),
    })
    industry = pd.DataFrame({"code": codes, "start_date": pd.Timestamp("2010-01-01"), "industry_code": "480101"})
    sz = pd.DataFrame(columns=["date", "code", "name_now", "name_before", "name_after"])
    sh = pd.DataFrame(columns=["code", "date", "title", "kind"])
    delisted = pd.DataFrame(columns=["code", "name", "list_date", "delist_date"])
    return universe, industry, sz, sh, delisted


def _index(dates):
    return pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["sh000001"] * len(dates) + ["sh000852"] * len(dates),
        "close": list(np.linspace(3000, 3200, len(dates))) * 2,
    })


def test_truncating_future_bars_does_not_change_signal_day():
    bars, dates = _bars()
    codes = sorted(bars.code.unique())
    meta = _meta(codes)
    cut = dates[-6]
    full = build_panel(bars, *meta)
    trunc = build_panel(bars[bars.date <= cut], *meta)
    left = full[full.date == cut].sort_values("code")
    right = trunc[trunc.date == cut].sort_values("code")
    for col in ["preclose", "up_limit", "is_up", "boards", "pre_ret5", "bias20", "vol_ratio", "amount20", "float_cap"]:
        a, b = left[col].to_numpy(), right[col].to_numpy()
        if a.dtype == bool:
            assert (a == b).all(), col
        else:
            assert np.allclose(a.astype(float), b.astype(float), equal_nan=True), col

    sent_full = build_sentiment(full, _index(dates))
    sent_cut = build_sentiment(trunc, _index(dates[dates <= cut]))
    for col in ["n_up", "broke_rate", "up_premium_close", "amount_ratio"]:
        assert np.isclose(sent_full.loc[cut, col], sent_cut.loc[cut, col], equal_nan=True), col

    # 候选因子同样不能因为后面多了几天而改变
    c_full = first_board_candidates(full, sent_full, dates=pd.DatetimeIndex([cut]))
    c_cut = first_board_candidates(trunc, sent_cut, dates=pd.DatetimeIndex([cut]))
    assert list(c_full.code) == list(c_cut.code)
    if len(c_full):
        assert np.allclose(c_full.overhead, c_cut.overhead, equal_nan=True)
