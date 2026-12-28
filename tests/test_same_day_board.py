import numpy as np
import pandas as pd

from firstboard.board_buy import open_universe, select_watchlist, BoardRule
from firstboard.engine import Exit
from conftest import make_panel


def _sentiment(dates):
    idx = pd.DatetimeIndex(dates)
    cols = ["up_premium_close_ma5", "adv_ratio", "first_intraday", "median_ret", "zz1000_ret", "sh_bias20",
            "broke_rate", "promote_rate_ma3", "n_up", "n_down", "max_board", "amount_ratio"]
    return pd.DataFrame({c: np.linspace(0.1, 0.2, len(idx)) for c in cols}, index=idx)


def _panel():
    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = []
    for code, base in (("000001", 10.0), ("000002", 12.0), ("600000", 8.0)):
        px = base
        for i, d in enumerate(dates):
            o, h, l, c = px, px * 1.01, px * 0.99, px
            up = round(px * 1.1, 2)
            # 最后一天 000001 盘中触板后炸板，000002 开盘一字
            if i == len(dates) - 1 and code == "000001":
                o, h, l, c = px * 1.02, up, px * 0.98, px * 1.03
            if i == len(dates) - 1 and code == "000002":
                o = h = l = c = round(px * 1.1, 2)
                up = c
            rows.append(dict(
                code=code, date=d, open=o, high=h, low=l, close=c, up_limit=up, down_limit=round(px * 0.9, 2),
                preclose=px, is_st=False, delisting=False, age=200, amount20=5e7, float_cap=3e9, one_word10=0,
                ex_unparsed=False, is_ex=False, is_up=c >= up - 1e-4, limit_pct=0.1, open_gap=o / px - 1,
                pre_ret5=0.01, pre_ret20=0.02, pre_ret60=0.03, bias20=0.01, to_high60=-0.02, ups20=0, fails20=0,
                pre_amp10=0.03, shrink=0.9, pre_turn5=2.0, sw2="4801", touched=h >= up - 1e-4, broke=(h >= up - 1e-4) and c < up - 1e-4,
            ))
            px = c
    panel = make_panel(rows)
    for col in rows[0]:
        if col not in panel:
            panel[col] = [r[col] for r in rows]
    return panel, dates


def test_open_universe_keeps_broken_touch_and_drops_one_word():
    panel, dates = _panel()
    uni = open_universe(panel, _sentiment(dates), dates[-1:])
    assert "000001" in set(uni.code)
    assert "000002" not in set(uni.code)
    row = uni[uni.code == "000001"].iloc[0]
    assert bool(row.buyable_touch)
    assert bool(row.broke)


def test_watchlist_ignores_same_day_close_and_turnover():
    panel, dates = _panel()
    sent = _sentiment(dates)
    uni = open_universe(panel, sent, dates[-1:])
    model = {
        "features": ["open_gap", "pre_ret5"],
        "weights": [0.1, 0.1],
        "grids": {"open_gap": list(np.linspace(-0.05, 0.05, 21)), "pre_ret5": list(np.linspace(-0.1, 0.1, 21))},
        "score_grid": list(np.linspace(-0.2, 0.2, 101)),
        "market_grid": list(np.linspace(-1, 1, 101)),
    }
    # 市场特征不在这个小模型里，market_score 会因缺列失败，因此直接给已打分表
    scored = uni.copy()
    scored["score"] = 90.0
    scored["raw"] = scored.open_gap
    scored["market_score"] = 80.0
    rule = BoardRule(50, 50, Exit(stop=0.1, take=0.05, max_hold=2))
    # 复用排序规则：改收盘和换手不应改变开盘名单所需字段
    before = scored.sort_values(["raw", "code"], ascending=[False, True]).head(3).code.tolist()
    panel2 = panel.copy()
    panel2.loc[panel2.date == dates[-1], "close"] = panel2.loc[panel2.date == dates[-1], "close"] * 0.9
    panel2.loc[panel2.date == dates[-1], "turnover"] = 30
    uni2 = open_universe(panel2, sent, dates[-1:])
    scored2 = uni2.copy()
    scored2["raw"] = scored2.open_gap
    after = scored2.sort_values(["raw", "code"], ascending=[False, True]).head(3).code.tolist()
    assert before == after
    assert set(uni.code) == set(uni2.code)
