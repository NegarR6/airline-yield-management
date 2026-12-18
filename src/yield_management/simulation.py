"""Rolling-horizon recourse simulation, VSS computation, and deterministic baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from .data import CLASSES, PERIODS, YieldProblemData
from .models import (
    DeterministicPlan,
    StageSolution,
    TransferMode,
    round_half_up,
    solve_deterministic_expected_demand,
    solve_perfect_information_hindsight,
    solve_period_1,
    solve_period_2,
    solve_period_3,
    solve_takeoff_allocation,
)


@dataclass(frozen=True)
class RollingHorizonResult:
    """Complete operational outcome across all 3 weeks."""

    stage_solutions: Dict[int, StageSolution]
    realized_sales: Dict[int, Dict[str, float]]
    realized_revenue_by_period: Dict[int, float]
    final_planes: int
    final_net_yield_integer_seats: float
    final_net_yield_continuous: float
    final_net_yield_floor_caps: float


@dataclass(frozen=True)
class VSSResult:
    """Formal Value of Stochastic Solution (Birge & Louveaux) and price-recourse value."""

    rp: float
    eev_stage1: float
    vss_stage1: float
    eev_all_prices: float
    price_recourse_value: float
    det_planes: int
    det_p1_options: Dict[str, int]


def run_rolling_horizon_stochastic(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> RollingHorizonResult:
    """Execute the 3-week stochastic programming policy with weekly recourse."""
    # --- Week 1 ---
    sol1 = solve_period_1(data, transfer_mode=transfer_mode)
    sales_p1 = {
        c: min(
            float(data.actual_demand[1][c][sol1.chosen_options[c]]),
            sol1.max_recommended_sales[c],
        )
        for c in CLASSES
    }
    rev_p1 = sum(sales_p1[c] * sol1.chosen_prices[c] for c in CLASSES)

    # --- Week 2 (Recourse) ---
    sol2 = solve_period_2(
        data,
        committed_sales_p1=sales_p1,
        committed_rev_p1=rev_p1,
        transfer_mode=transfer_mode,
    )
    sales_p2 = {
        c: min(
            float(data.actual_demand[2][c][sol2.chosen_options[c]]),
            sol2.max_recommended_sales[c],
        )
        for c in CLASSES
    }
    rev_p2 = sum(sales_p2[c] * sol2.chosen_prices[c] for c in CLASSES)

    committed_p12 = {c: sales_p1[c] + sales_p2[c] for c in CLASSES}
    committed_rev_p12 = rev_p1 + rev_p2

    # --- Week 3 (Recourse) ---
    sol3 = solve_period_3(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        transfer_mode=transfer_mode,
    )

    # --- Take-Off Realization (fleet locked to Period 3's final commitment) ---
    # 1) Integer seats + rounded caps (matching Williams Section 14.24: £184,780)
    yield_int, planes_int, sales_p3_int = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=sol3.chosen_options,
        max_rec_sales_p3=sol3.max_recommended_sales,
        transfer_mode=transfer_mode,
        integer_seats=True,
        fixed_planes=sol3.planes_booked,
        cap_rounding="round",
    )
    # 2) Continuous seats with unrounded 10% transfer caps (£184,474)
    yield_cont, _, _ = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=sol3.chosen_options,
        max_rec_sales_p3=sol3.max_recommended_sales,
        transfer_mode=transfer_mode,
        integer_seats=False,
        fixed_planes=sol3.planes_booked,
        cap_rounding="none",
    )
    # 3) Integer seats + strict floor caps (never exceeding 10% single-plane cap: £183,760)
    yield_floor, _, _ = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=sol3.chosen_options,
        max_rec_sales_p3=sol3.max_recommended_sales,
        transfer_mode=transfer_mode,
        integer_seats=True,
        fixed_planes=sol3.planes_booked,
        cap_rounding="floor",
    )

    rev_p3 = sum(sales_p3_int[c] * sol3.chosen_prices[c] for c in CLASSES)

    return RollingHorizonResult(
        stage_solutions={1: sol1, 2: sol2, 3: sol3},
        realized_sales={1: sales_p1, 2: sales_p2, 3: sales_p3_int},
        realized_revenue_by_period={1: rev_p1, 2: rev_p2, 3: rev_p3},
        final_planes=planes_int,
        final_net_yield_integer_seats=yield_int,
        final_net_yield_continuous=yield_cont,
        final_net_yield_floor_caps=yield_floor,
    )


def compute_vss(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> VSSResult:
    """Compute classical VSS = RP - EEV(n, p1) and all-period static price EEV."""
    rp_sol = solve_period_1(data, transfer_mode=transfer_mode)
    det_plan = solve_deterministic_expected_demand(data, transfer_mode=transfer_mode)

    eev_s1_sol = solve_period_1(
        data,
        transfer_mode=transfer_mode,
        fixed_planes=det_plan.planes_booked,
        fixed_p1_options=det_plan.chosen_options[1],
    )
    eev_all_sol = solve_period_1(
        data,
        transfer_mode=transfer_mode,
        fixed_planes=det_plan.planes_booked,
        fixed_all_price_options=det_plan.chosen_options,
    )

    return VSSResult(
        rp=rp_sol.expected_net_yield,
        eev_stage1=eev_s1_sol.expected_net_yield,
        vss_stage1=rp_sol.expected_net_yield - eev_s1_sol.expected_net_yield,
        eev_all_prices=eev_all_sol.expected_net_yield,
        price_recourse_value=rp_sol.expected_net_yield - eev_all_sol.expected_net_yield,
        det_planes=det_plan.planes_booked,
        det_p1_options=det_plan.chosen_options[1],
    )


def evaluate_deterministic_against_actual(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> Tuple[DeterministicPlan, Dict[int, Dict[str, float]], float]:
    """Static deterministic expected-demand plan evaluated strictly against actual demand."""
    plan = solve_deterministic_expected_demand(data, transfer_mode=transfer_mode)

    realized_sales: Dict[int, Dict[str, float]] = {}
    gross_revenue = 0.0
    for t in PERIODS:
        realized_sales[t] = {}
        for c in CLASSES:
            opt = plan.chosen_options[t][c]
            sold = min(round_half_up(plan.planned_sales[t][c]), data.actual_demand[t][c][opt])
            realized_sales[t][c] = float(sold)
            gross_revenue += sold * plan.chosen_prices[t][c]

    net_yield = gross_revenue - data.plane_cost * plan.planes_booked
    return plan, realized_sales, net_yield


def run_rolling_horizon_deterministic(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    round_expected_demand: bool = True,
) -> Tuple[float, int, Dict[int, Dict[str, float]]]:
    """Fairer deterministic baseline: re-solve expected-demand MILP weekly."""
    # Week 1
    p1 = solve_deterministic_expected_demand(
        data,
        transfer_mode=transfer_mode,
        start_period=1,
        round_expected_demand=round_expected_demand,
    )
    sales_p1 = {
        c: float(
            min(
                round_half_up(p1.planned_sales[1][c]),
                data.actual_demand[1][c][p1.chosen_options[1][c]],
            )
        )
        for c in CLASSES
    }
    rev_p1 = sum(sales_p1[c] * p1.chosen_prices[1][c] for c in CLASSES)

    # Week 2 re-optimization
    p2 = solve_deterministic_expected_demand(
        data,
        transfer_mode=transfer_mode,
        start_period=2,
        committed_sales=sales_p1,
        committed_rev=rev_p1,
        round_expected_demand=round_expected_demand,
    )
    sales_p2 = {
        c: float(
            min(
                round_half_up(p2.planned_sales[2][c]),
                data.actual_demand[2][c][p2.chosen_options[2][c]],
            )
        )
        for c in CLASSES
    }
    rev_p2 = sum(sales_p2[c] * p2.chosen_prices[2][c] for c in CLASSES)

    committed_p12 = {c: sales_p1[c] + sales_p2[c] for c in CLASSES}
    committed_rev_p12 = rev_p1 + rev_p2

    # Week 3 re-optimization + take-off realization
    p3 = solve_deterministic_expected_demand(
        data,
        transfer_mode=transfer_mode,
        start_period=3,
        committed_sales=committed_p12,
        committed_rev=committed_rev_p12,
        round_expected_demand=round_expected_demand,
    )
    final_yield, final_planes, sales_p3 = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=p3.chosen_options[3],
        max_rec_sales_p3=p3.planned_sales[3],
        transfer_mode=transfer_mode,
        integer_seats=True,
        fixed_planes=p3.planes_booked,
        cap_rounding="round",
    )
    return final_yield, final_planes, {1: sales_p1, 2: sales_p2, 3: sales_p3}


def evaluate_deterministic_with_topup(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> Tuple[float, int, Dict[int, Dict[str, float]]]:
    """Deterministic plan with Week 3 'topping up' (Williams p. 378) up to actual demand."""
    plan, det_sales, _ = evaluate_deterministic_against_actual(
        data, transfer_mode=transfer_mode
    )
    committed_p12 = {c: det_sales[1][c] + det_sales[2][c] for c in CLASSES}
    committed_rev_p12 = sum(
        det_sales[t][c] * plan.chosen_prices[t][c] for t in (1, 2) for c in CLASSES
    )
    p3_full_actual_cap = {
        c: float(data.actual_demand[3][c][plan.chosen_options[3][c]]) for c in CLASSES
    }
    final_yield, final_planes, sales_p3 = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=plan.chosen_options[3],
        max_rec_sales_p3=p3_full_actual_cap,
        transfer_mode=transfer_mode,
        integer_seats=True,
        fixed_planes=plan.planes_booked,
        cap_rounding="round",
    )
    return final_yield, final_planes, {1: det_sales[1], 2: det_sales[2], 3: sales_p3}


def evaluate_perfect_information(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> Tuple[float, int, Dict[int, Dict[str, float]]]:
    """Wrapper returning hindsight upper bound (perfect foresight of actual demand)."""
    return solve_perfect_information_hindsight(
        data, transfer_mode=transfer_mode, integer_seats=False
    )