"""Automated verification tests for Williams (5th ed.) benchmarks, equivalence, VSS, duality & breakpoints."""

from dataclasses import replace

import pytest

from src.yield_management.data import CLASSES, PERIODS, load_williams_data
from src.yield_management.models import (
    analyze_period_1_lp_relaxation,
    analyze_takeoff_duality,
    compute_fleet_breakpoints,
    solve_period_1_with_dimensions,
    solve_takeoff_allocation,
)
from src.yield_management.simulation import (
    compute_vss,
    evaluate_deterministic_against_actual,
    evaluate_deterministic_with_topup,
    evaluate_perfect_information,
    run_rolling_horizon_deterministic,
    run_rolling_horizon_stochastic,
)


def test_williams_section_14_24_exact_benchmarks() -> None:
    """Verify exact reproduction of Williams's reported weekly expected and final yields."""
    data = load_williams_data()
    res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")

    assert res.stage_solutions[1].expected_net_yield == pytest.approx(169_543.62, abs=0.5)
    assert res.stage_solutions[2].expected_net_yield == pytest.approx(172_968.66, abs=0.5)
    assert res.stage_solutions[3].expected_net_yield == pytest.approx(176_392.40, abs=0.5)

    assert res.stage_solutions[1].chosen_prices == {"First": 1200, "Business": 900, "Economy": 500}
    assert res.stage_solutions[2].chosen_prices == {"First": 1150, "Business": 1100, "Economy": 700}
    assert res.stage_solutions[3].chosen_prices == {"First": 1500, "Business": 800, "Economy": 480}

    assert res.final_planes == 3
    assert res.final_net_yield_integer_seats == pytest.approx(184_780.0, abs=1.0)
    assert res.final_net_yield_continuous == pytest.approx(184_474.0, abs=1.0)
    assert res.final_net_yield_floor_caps == pytest.approx(183_760.0, abs=1.0)


def test_compact_model_matches_williams_big_m_formulation() -> None:
    """Prove exact equivalence and dimension reduction (982/1200 -> 631/498) vs. Williams Big-M."""
    data = load_williams_data()
    compact_sol, compact_dims = solve_period_1_with_dimensions(
        data, transfer_mode="williams_book", include_big_m_revenue=False
    )
    bigm_sol, bigm_dims = solve_period_1_with_dimensions(
        data, transfer_mode="williams_book", include_big_m_revenue=True
    )

    assert compact_dims.num_variables == 631
    assert compact_dims.num_constraints == 498
    assert bigm_dims.num_variables == 982
    assert bigm_dims.num_constraints == 1_200

    assert bigm_dims.num_variables - compact_dims.num_variables == 351
    assert bigm_dims.num_constraints - compact_dims.num_constraints == 702

    assert compact_sol.expected_net_yield == pytest.approx(bigm_sol.expected_net_yield, abs=1e-4)
    assert compact_sol.planes_booked == bigm_sol.planes_booked
    assert compact_sol.chosen_prices == bigm_sol.chosen_prices


def test_vss_and_price_recourse_value() -> None:
    """Standard Stage-1 VSS is 0 (identical n & p1), while multi-week price recourse is ~£2,380."""
    data = load_williams_data()
    vss = compute_vss(data, transfer_mode="williams_book")

    assert vss.rp == pytest.approx(169_543.62, abs=0.5)
    assert vss.vss_stage1 == pytest.approx(0.0, abs=1e-4)
    assert vss.eev_all_prices == pytest.approx(167_163.65, abs=1.0)
    assert vss.price_recourse_value == pytest.approx(2_379.97, abs=1.0)


def test_exact_analytical_fleet_breakpoints() -> None:
    """Verify exact R*_n revenues and all 6 analytical plane-cost breakpoints (n = 0..6)."""
    data = load_williams_data()
    rows = {r.planes: r for r in compute_fleet_breakpoints(data, transfer_mode="williams_book")}

    assert rows[0].expected_gross_revenue == pytest.approx(0.0, abs=1e-4)
    assert rows[1].marginal_revenue == pytest.approx(129_788.8, abs=1.0)
    assert rows[2].marginal_revenue == pytest.approx(106_738.1, abs=1.0)
    assert rows[3].marginal_revenue == pytest.approx(83_016.7, abs=1.0)
    assert rows[4].marginal_revenue == pytest.approx(38_648.1, abs=1.0)
    assert rows[5].marginal_revenue == pytest.approx(6_643.8, abs=1.0)
    assert rows[6].marginal_revenue == pytest.approx(264.5, abs=1.0)

    # Optimal interval for n* = 3
    assert rows[3].cost_min == pytest.approx(38_648.1, abs=1.0)
    assert rows[3].cost_max == pytest.approx(83_016.7, abs=1.0)


def test_deterministic_baselines_and_perfect_information_ordering() -> None:
    """Verify strict static baseline, rolling deterministic, topping-up, and hindsight ordering."""
    data = load_williams_data()
    det_plan, det_sales, det_static = evaluate_deterministic_against_actual(
        data, transfer_mode="williams_book"
    )
    det_rolling, _, _ = run_rolling_horizon_deterministic(data, transfer_mode="williams_book")
    det_topup, _, _ = evaluate_deterministic_with_topup(data, transfer_mode="williams_book")
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    pi_yield, _, _ = evaluate_perfect_information(data, transfer_mode="williams_book")

    total_sold = sum(det_sales[t][c] for t in PERIODS for c in CLASSES)
    assert det_plan.planes_booked == 3
    assert total_sold == 361
    assert det_static == pytest.approx(174_760.0, abs=1.0)
    assert det_topup == pytest.approx(183_660.0, abs=1.0)

    assert det_static < det_rolling < det_topup < book_res.final_net_yield_integer_seats < pi_yield


def test_adjacent_fleet_transfer_and_ablation() -> None:
    """Verify per-fleet adjacent extension and fleet-scaled-only ablation both improve on book."""
    data = load_williams_data()
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    ablation_res = run_rolling_horizon_stochastic(data, transfer_mode="fleet_scaled_only")
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")

    assert ext_res.stage_solutions[1].expected_net_yield >= book_res.stage_solutions[1].expected_net_yield
    assert ext_res.final_net_yield_integer_seats == pytest.approx(191_160.0, abs=1.0)
    assert ablation_res.final_net_yield_integer_seats >= book_res.final_net_yield_integer_seats


def test_takeoff_locks_period_3_fleet_size_and_integer_transfers() -> None:
    """Fleet size at take-off must remain fixed to Period 3's committed booking."""
    data = load_williams_data()
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")

    assert ext_res.final_planes == ext_res.stage_solutions[3].planes_booked == 3
    assert ext_res.final_net_yield_integer_seats == pytest.approx(191_160.0, abs=1.0)


def test_invalid_scenario_probabilities_raise_value_error() -> None:
    """Data validation must reject scenario probabilities that do not sum to 1.0."""
    data = load_williams_data()
    with pytest.raises(ValueError, match="must sum to 1.0"):
        replace(data, scenario_probs={1: 0.2, 2: 0.7, 3: 0.2})


def test_invalid_fixed_planes_raises_value_error() -> None:
    """Out-of-bounds fixed_planes must fail fast with ValueError."""
    data = load_williams_data()
    with pytest.raises(ValueError, match="fixed_planes must be in"):
        solve_takeoff_allocation(
            data,
            committed_sales_p12={"First": 0.0, "Business": 0.0, "Economy": 0.0},
            committed_rev_p12=0.0,
            chosen_options_p3={"First": 1, "Business": 1, "Economy": 1},
            max_rec_sales_p3={"First": 10.0, "Business": 10.0, "Economy": 10.0},
            fixed_planes=data.max_planes + 1,
        )


def test_compact_and_bigm_have_identical_lp_relaxation() -> None:
    """Prove numerically that compact reformulation is smaller (not tighter): identical LP bound."""
    data = load_williams_data()
    rep = analyze_period_1_lp_relaxation(data, transfer_mode="williams_book")

    assert rep.compact_lp_optimum == pytest.approx(rep.bigm_lp_optimum, rel=1e-6)
    assert rep.compact_lp_optimum >= rep.milp_optimum - 1e-6
    assert rep.integrality_gap_pct >= 0.0


def test_takeoff_shadow_prices_and_complementary_slackness() -> None:
    """Verify exact LP shadow prices and complementary slackness at Take-Off."""
    data = load_williams_data()

    # 1) Williams Book Take-Off LP
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    c_p12 = {c: book_res.realized_sales[1][c] + book_res.realized_sales[2][c] for c in CLASSES}
    rev_p12 = book_res.realized_revenue_by_period[1] + book_res.realized_revenue_by_period[2]
    obj_book, rows_book = analyze_takeoff_duality(
        data,
        committed_sales_p12=c_p12,
        committed_rev_p12=rev_p12,
        chosen_options_p3=book_res.stage_solutions[3].chosen_options,
        max_rec_sales_p3=book_res.stage_solutions[3].max_recommended_sales,
        transfer_mode="williams_book",
        fixed_planes=3,
    )
    duals_b = {row.constraint_name: row for row in rows_book}
    assert obj_book == pytest.approx(184_474.0, abs=1e-4)
    assert duals_b["cap_First"].shadow_price == pytest.approx(1_500.0, abs=1e-4)
    assert duals_b["cap_Business"].shadow_price == pytest.approx(800.0, abs=1e-4)
    assert duals_b["cap_Economy"].shadow_price == pytest.approx(480.0, abs=1e-4)
    assert duals_b["vlim_First"].shadow_price == pytest.approx(700.0, abs=1e-4)
    assert duals_b["ulim_Economy"].shadow_price == pytest.approx(320.0, abs=1e-4)
    for row in rows_book:
        if row.constraint_name != "transfer_balance":
            assert abs(row.shadow_price * row.slack) < 1e-4

    # 2) Per-Fleet Adjacent Extension Take-Off LP
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")
    obj_ext, rows_ext = analyze_takeoff_duality(
        data,
        committed_sales_p12=c_p12,
        committed_rev_p12=rev_p12,
        chosen_options_p3=ext_res.stage_solutions[3].chosen_options,
        max_rec_sales_p3=ext_res.stage_solutions[3].max_recommended_sales,
        transfer_mode="per_fleet_adjacent",
        fixed_planes=3,
    )
    duals_e = {row.constraint_name: row for row in rows_ext}
    assert obj_ext == pytest.approx(191_192.0, abs=1e-4)
    assert duals_e["cap_First"].shadow_price == pytest.approx(800.0, abs=1e-4)
    assert duals_e["dem_W3_First"].shadow_price == pytest.approx(700.0, abs=1e-4)
    assert duals_e["tlim_Business"].shadow_price == pytest.approx(0.0, abs=1e-4)
    assert duals_e["tlim_Economy"].shadow_price == pytest.approx(320.0, abs=1e-4)
    for row in rows_ext:
        assert abs(row.shadow_price * row.slack) < 1e-4