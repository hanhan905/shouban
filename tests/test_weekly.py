import pandas as pd

from firstboard import review
from conftest import make_panel


def test_weekly_report_lists_cash_miss_and_loss(tmp_path):
    rows = []
    for code, path in {
        "000001": [("2026-12-23", 10, 11, 10, 11, 11), ("2026-12-24", 11.2, 11.8, 11.1, 11.7, 12.1)],
        "000002": [("2026-12-23", 10, 11, 10, 11, 11), ("2026-12-24", 11.0, 11.2, 10.2, 10.4, 12.1)],
    }.items():
        for date, o, h, l, c, up in path:
            rows.append(dict(code=code, date=date, open=o, high=h, low=l, close=c, up_limit=up,
                             down_limit=9, boards=1, one_word=False, is_up=True, name=code))
    panel = make_panel(rows)
    panel["boards"] = 1
    panel["one_word"] = False
    sentiment = pd.DataFrame({
        "n_up": [20, 22], "n_broke": [5, 6], "n_down": [3, 4], "max_board": [3, 4],
    }, index=pd.to_datetime(["2026-12-23", "2026-12-24"]))
    ledger = [
        {"signal_date": "2026-12-23", "action": "出手", "market_score": 91,
         "picks": [{"code": "000002", "name": "亏", "score": 96, "status": "closed", "net": -0.03,
                    "exit_reason": "止损"}]},
        {"signal_date": "2026-12-24", "action": "空仓", "market_score": 60, "picks": []},
    ]
    pool = tmp_path / "limitup_pool"
    pool.mkdir()
    (pool / "2026-12-23.jsonl").write_text(
        '{"pool":"limit_up","code":"000001","industry":"元件","reason":"消费电子","first_seal":"09:40:00","breaks":0}\n',
        encoding="utf-8",
    )
    (pool / "2026-12-23.meta.json").write_text('{"sources_ok":["eastmoney","tonghuashun"]}', encoding="utf-8")
    report = review.weekly_review(
        panel, sentiment, ledger, pd.to_datetime(["2026-12-23", "2026-12-24"]),
        "2026-12-24", pool_root=pool,
    )
    text = review.render_weekly(report)
    assert report["cash_days"] == ["2026-12-24"]
    assert report["closed_trades"] == 1
    assert report["win_rate"] == 0
    assert report["wrong"][0]["code"] == "000002"
    assert report["missed"][0]["code"] == "000001"
    assert "漏抓的高溢价首板" in text
    assert "不修改冻结参数" in text or "保持不变" in text
    assert report["frozen"]["min_market"] == 90
