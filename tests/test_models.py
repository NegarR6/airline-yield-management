"""Automated verification tests against Williams (5th ed.) Section 14.24 benchmarks."""

from dataclasses import replace
import pytest

from src.yield_management.data import CLASSES, PERIODS, load_williams_data
from src.yield_management.simulation import (
    evaluate_deterministic_against_actual,
    run_rolling_horizon_stochastic,
)


def test_williams_section_14_24_exact_benchmarks() -> None:
    """Verify that our solver reproduces Williams's reported expected and final yields."""
    data = load_williams_data()
    res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")

    assert res.stage_solutions[1].expected_net_yield == pytest.approx(169_544.0, abs=1.0)
    assert res.stage_solutions[2].expected_net_yield == pytest.approx(172_969.0, abs=1.0)
    assert res.stage_solutions[3].expected_net_yield == pytest.approx(176_392.0, abs=1.0)

    assert res.stage_solutions[1].chosen_prices == {"First": 1200, "Business": 900, "Economy": 500}
    assert res.stage_solutions[2].chosen_prices == {"First": 1150, "Business": 1100, "Economy": 700}
    assert res.stage_solutions[3].chosen_prices == {"First": 1500, "Business": 800, "Economy": 480}

    assert res.final_planes == 3
    assert res.final_net_yield_integer_seats == pytest.approx(184_780.0, abs=1.0)


def test_adjacent_fleet_transfer_improves_or_matches_book() -> None:
    """Per-fleet 10% transfer (0.1*C_c*n) is less restrictive for n=3 than 0.1*C_c."""
    data = load_williams_data()
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")

    assert ext_res.stage_solutions[1].expected_net_yield >= book_res.stage_solutions[1].expected_net_yield
    assert ext_res.final_net_yield_integer_seats == pytest.approx(191_160.0, abs=1.0)


def test_deterministic_expected_demand_strict_realization() -> None:
    """Verify strict actual-demand capping for the deterministic expected-demand benchmark."""
    data = load_williams_data()
    det_plan, det_sales, det_net = evaluate_deterministic_against_actual(
        data, transfer_mode="williams_book"
    )

    total_sold = sum(det_sales[t][c] for t in PERIODS for c in CLASSES)
    assert det_plan.planes_booked == 3
    assert total_sold == 361
    assert det_net == pytest.approx(174_760.0, abs=1.0)


def test_invalid_scenario_probabilities_raise_value_error() -> None:
    """Data validation must reject scenario probabilities that do not sum to 1.0."""
    data = load_williams_data()
    with pytest.raises(ValueError, match="must sum to 1.0"):
        replace(data, scenario_probs={1: 0.2, 2: 0.7, 3: 0.2})

def test_takeoff_locks_period_3_fleet_size_and_integer_transfers() -> None:
    """Fleet size at take-off must remain fixed to Period 3's committed booking."""
    data = load_williams_data()
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")

    assert ext_res.final_planes == ext_res.stage_solutions[3].planes_booked == 3
    assert ext_res.final_net_yield_integer_seats == pytest.approx(191_160.0, abs=1.0)