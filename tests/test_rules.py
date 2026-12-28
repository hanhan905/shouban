import numpy as np
import pandas as pd

from firstboard.rules import (
    CHINEXT, MAIN, STAR, ex_reference_price, limit_down_price, limit_pct, limit_up_price, no_limit_days, round_price,
)


def test_limit_pct_regime_changes():
    assert limit_pct(MAIN, "2024-01-02", False) == 0.10
    assert limit_pct(MAIN, "2024-01-02", True) == 0.05
    assert limit_pct(MAIN, "2026-07-06", True) == 0.10
    assert limit_pct(CHINEXT, "2020-08-21", False) == 0.10
    assert limit_pct(CHINEXT, "2020-08-21", True) == 0.05
    assert limit_pct(CHINEXT, "2020-08-24", False) == 0.20
    assert limit_pct(CHINEXT, "2020-08-24", True) == 0.20
    assert limit_pct(STAR, "2024-01-02", True) == 0.20


def test_limit_price_rounds_half_up_to_cent():
    assert float(round_price(1.005)) == 1.01
    assert float(limit_up_price(10.00, 0.10)) == 11.00
    assert float(limit_up_price(10.01, 0.10)) == 11.01
    assert float(limit_down_price(10.01, 0.10)) == 9.01
    assert float(limit_up_price(1.15, 0.05)) == 1.21


def test_new_listing_has_no_normal_limit():
    assert no_limit_days(STAR, "2024-01-02") == 5
    assert no_limit_days(CHINEXT, "2020-08-24") == 5
    assert no_limit_days(CHINEXT, "2020-08-21") == 1
    assert no_limit_days(MAIN, "2023-04-10") == 5
    assert no_limit_days(MAIN, "2023-04-07") == 1


def test_ex_reference_price_cash_and_bonus():
    assert ex_reference_price(10.0, "10派1元") == 9.90
    assert ex_reference_price(10.0, "10转10股") == 5.00
    assert ex_reference_price(12.34, "Q:11.11") == 11.11
    assert ex_reference_price(10.0, "无法解析") is None


def test_vectorized_limit_pct_matches_scalar():
    dates = pd.to_datetime(["2020-08-21", "2020-08-24"])
    got = limit_pct(CHINEXT, dates, np.array([False, False]))
    assert list(got) == [0.10, 0.20]
