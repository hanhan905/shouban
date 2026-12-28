from firstboard.engine import Costs


def test_stamp_tax_cut_on_2023_08_28():
    c = Costs()
    assert c.stamp("2023-08-25") == 0.001
    assert c.stamp("2023-08-28") == 0.0005


def test_round_trip_cost_matches_hand_calculation():
    c = Costs(commission=0.00025, slippage=0.0015)
    # 价格收益为 0 时，净收益就是双边成本。
    before = c.net(0.0, "2023-08-25")
    after = c.net(0.0, "2023-08-28")
    paid = 1.0015 * 1.00025
    recv_before = 0.9985 * (1 - 0.00025 - 0.001)
    recv_after = 0.9985 * (1 - 0.00025 - 0.0005)
    assert abs(before - (recv_before / paid - 1)) < 1e-12
    assert abs(after - (recv_after / paid - 1)) < 1e-12
    assert after > before  # 印花税下调后成本更低
    assert before < -0.004


def test_zero_cost_leaves_gross_return_unchanged():
    c = Costs(commission=0, slippage=0, stamp_before=0, stamp_after=0)
    assert abs(c.net(0.05, "2024-01-02") - 0.05) < 1e-12
