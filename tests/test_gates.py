import numpy as np
import pandas as pd

from firstboard.strategy import Strategy, reasons_for_cash, select


def _model():
    feats = ["mkt_n_up", "turnover"]
    grid = list(np.linspace(0, 100, 201))
    return {
        "features": feats,
        "weights": [0.0, 1.0],
        "grids": {f: grid for f in feats},
        "score_grid": list(np.linspace(-1, 1, 1001)),
        "market_grid": list(np.linspace(-1, 1, 1001)),
    }


def _cands():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
        "code": ["000001", "000002", "000001"],
        "row": [0, 1, 2],
        "mkt_n_up": [10.0, 10.0, 80.0],
        "turnover": [5.0, 40.0, 40.0],
    })


def test_market_gate_forces_cash():
    sentiment = pd.DataFrame({"n_up": [10.0, 80.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    # 情绪分由 n_up 的样本内位置决定；把及格线抬到 100 以上，任何一天都空仓。
    picks = select(_cands(), _model(), sentiment, Strategy(min_market=100.1, min_score=0))
    assert picks.empty
    reasons = reasons_for_cash(40.0, 2, 99.0, Strategy(min_market=90, min_score=95))
    assert any("情绪分" in r for r in reasons)


def test_score_gate_and_top_k():
    sentiment = pd.DataFrame({"n_up": [50.0, 50.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    model = _model()
    # 权重只看 turnover，高换手得分更高。及格线放到 0，应选出当日最高的一只。
    picks = select(_cands(), model, sentiment, Strategy(min_market=0, min_score=0, top_k=1))
    day = picks[picks.date == "2024-01-02"]
    assert list(day.code) == ["000002"]


def test_cash_reason_when_no_candidate_clears_score():
    reasons = reasons_for_cash(95.0, 4, 80.0, Strategy(min_market=90, min_score=95))
    assert reasons == ["最高综合分 80.0 低于及格线 95"]
    assert reasons_for_cash(95.0, 0, None) == ["当日没有通过硬性过滤的首板"]
