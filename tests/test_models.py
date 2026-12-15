"""Automated verification tests against Williams (5th ed.) Section 14.24 benchmarks."""

import pytest

from src.yield_management.data import load_williams_data
from src.yield_management.simulation import run_rolling_horizon_stochastic


def test_williams_section_14_24_exact_benchmarks() -> None:
    """Verify that our solver reproduces Williams's reported expected and final yields."""
    data = load_williams_data()
    res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")

    # Book Section 14.24 expected revenues at start of Periods 1, 2, 3
    assert res.stage_solutions[1].expected_net_yield == pytest.approx(169_544.0, abs=1.0)
    assert res.stage_solutions[2].expected_net_yield == pytest.approx(172_969.0, abs=1.0)
    assert res.stage_solutions[3].expected_net_yield == pytest.approx(176_392.0, abs=1.0)

    # Book optimal prices
    assert res.stage_solutions[1].chosen_prices == {"First": 1200, "Business": 900, "Economy": 500}
    assert res.stage_solutions[2].chosen_prices == {"First": 1150, "Business": 1100, "Economy": 700}
    assert res.stage_solutions[3].chosen_prices == {"First": 1500, "Business": 800, "Economy": 480}

    # Final take-off operational solution (rounded integer seats)
    assert res.final_planes == 3
    assert res.final_net_yield_integer_seats == pytest.approx(184_780.0, abs=1.0)


def test_adjacent_fleet_transfer_improves_or_matches_book() -> None:
    """Per-fleet 10% transfer (0.1*C_c*n) is less restrictive for n=3 than 0.1*C_c."""
    data = load_williams_data()
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")

    assert ext_res.stage_solutions[1].expected_net_yield >= book_res.stage_solutions[1].expected_net_yield