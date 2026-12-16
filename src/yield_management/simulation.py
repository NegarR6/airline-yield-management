"""Rolling-horizon recourse simulation and deterministic benchmark evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from .data import CLASSES, PERIODS, YieldProblemData
from .models import (
    DeterministicPlan,
    StageSolution,
    TransferMode,
    solve_deterministic_expected_demand,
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
    # 1) Integer seats and physical integer transfers (matching Williams Section 14.24)
    yield_int, planes_int, sales_p3_int = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=sol3.chosen_options,
        max_rec_sales_p3=sol3.max_recommended_sales,
        transfer_mode=transfer_mode,
        integer_seats=True,
        fixed_planes=sol3.planes_booked,
    )
    # 2) Continuous seat counts with unrounded 10% transfer caps
    yield_cont, _, _ = solve_takeoff_allocation(
        data,
        committed_sales_p12=committed_p12,
        committed_rev_p12=committed_rev_p12,
        chosen_options_p3=sol3.chosen_options,
        max_rec_sales_p3=sol3.max_recommended_sales,
        transfer_mode=transfer_mode,
        integer_seats=False,
        fixed_planes=sol3.planes_booked,
    )

    rev_p3 = sum(sales_p3_int[c] * sol3.chosen_prices[c] for c in CLASSES)

    return RollingHorizonResult(
        stage_solutions={1: sol1, 2: sol2, 3: sol3},
        realized_sales={1: sales_p1, 2: sales_p2, 3: sales_p3_int},
        realized_revenue_by_period={1: rev_p1, 2: rev_p2, 3: rev_p3},
        final_planes=planes_int,
        final_net_yield_integer_seats=yield_int,
        final_net_yield_continuous=yield_cont,
    )


def evaluate_deterministic_against_actual(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> Tuple[DeterministicPlan, Dict[int, Dict[str, float]], float]:
    """Run deterministic expected-demand plan and evaluate strictly on actual demand."""
    plan = solve_deterministic_expected_demand(data, transfer_mode=transfer_mode)

    # Actual sales in each period cannot exceed either planned allocation or realized demand
    realized_sales: Dict[int, Dict[str, float]] = {}
    gross_revenue = 0.0
    for t in PERIODS:
        realized_sales[t] = {}
        for c in CLASSES:
            opt = plan.chosen_options[t][c]
            sold = min(round(plan.planned_sales[t][c]), data.actual_demand[t][c][opt])
            realized_sales[t][c] = float(sold)
            gross_revenue += sold * plan.chosen_prices[t][c]

    net_yield = gross_revenue - data.plane_cost * plan.planes_booked
    return plan, realized_sales, net_yield