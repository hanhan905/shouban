import json

from firstboard import pools


def _em():
    return {
        "available": True,
        "reported_count": 1,
        "rows": [{
            "c": "603232", "n": "格尔软件", "p": 24620, "fund": 106262677,
            "fbt": 143012, "lbt": 143012, "zbc": 0, "lbc": 1, "hybk": "软件开发", "zdp": 10.0,
        }],
    }


def _ths():
    return {
        "available": True,
        "reported_count": 1,
        "rows": [{
            "code": "603232", "name": "格尔软件", "latest": 24.62,
            "first_limit_up_time": "1798180212", "last_limit_up_time": "1798180212",
            "order_amount": 106262677.0, "open_num": None, "high_days": "首板",
            "reason_type": "抗量子密码+AI安全+网络安全", "limit_up_type": "换手板", "change_rate": 10.0089,
        }],
    }


def test_collect_falls_back_and_keeps_missing_fields(tmp_path):
    def boom():
        raise pools.PoolSourceError("eastmoney down")

    fetchers = {
        "eastmoney_zt": boom,
        "eastmoney_zb": boom,
        "eastmoney_dt": boom,
        "tonghuashun_zt": _ths,
        "tonghuashun_zb": lambda: {"available": True, "reported_count": 0, "rows": []},
    }
    result = pools.collect_day("2026-12-25", fetchers=fetchers)
    assert result["meta"]["errors"]["eastmoney_zt"]
    assert result["rows"][0]["reason"].startswith("抗量子密码")
    assert result["rows"][0]["industry"] is None
    assert result["rows"][0]["breaks"] is None
    assert "concept" in result["rows"][0]["missing"]
    meta = pools.write_day(result, root=tmp_path, force=True)
    assert meta["write"] == "written"
    again = pools.collect_and_store("2026-12-25", root=tmp_path, fetchers=fetchers)
    assert again.get("skipped") is not True  # 有错误时不算完整，允许重试
    lines = (tmp_path / "2026-12-25.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_complete_snapshot_is_idempotent(tmp_path):
    fetchers = {
        "eastmoney_zt": _em,
        "eastmoney_zb": lambda: {"available": True, "rows": [], "reported_count": 0},
        "eastmoney_dt": lambda: {"available": True, "rows": [{"c": "1"}], "reported_count": 1},
        "tonghuashun_zt": _ths,
        "tonghuashun_zb": lambda: {"available": False, "rows": [], "reported_count": 0},
    }
    first = pools.collect_and_store("2026-12-25", root=tmp_path, fetchers=fetchers)
    second = pools.collect_and_store("2026-12-25", root=tmp_path, fetchers=fetchers)
    assert first["complete"] is True
    assert second["skipped"] is True
    row = json.loads((tmp_path / "2026-12-25.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["industry"] == "软件开发"
    assert row["reason"].startswith("抗量子密码")
    assert row["first_seal"] == "14:30:12"
    assert row["breaks"] == 0


def test_both_sources_fail_writes_no_fake_rows(tmp_path):
    def boom():
        raise pools.PoolSourceError("down")

    fetchers = {k: boom for k in ("eastmoney_zt", "eastmoney_zb", "eastmoney_dt", "tonghuashun_zt", "tonghuashun_zb")}
    meta = pools.collect_and_store("2026-12-25", root=tmp_path, fetchers=fetchers)
    assert meta["complete"] is False
    assert not (tmp_path / "2026-12-25.jsonl").exists()
    assert meta["errors"]
