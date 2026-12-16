"""MILP formulations for multi-stage Stochastic and Deterministic Yield Management."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple
import pulp

from .data import CLASSES, OPTIONS, PERIODS, SCENARIOS, YieldProblemData

TransferMode = Literal["williams_book", "per_fleet_adjacent"]


@dataclass(frozen=True)
class StageSolution:
    """Result of solving a single planning stage."""

    period: int
    expected_net_yield: float
    planes_booked: int
    chosen_options: Dict[str, int]
    chosen_prices: Dict[str, float]
    max_recommended_sales: Dict[str, float]
    solver_status: str


@dataclass(frozen=True)
class DeterministicPlan:
    """Result of the expected-demand deterministic model solved at Period 1."""

    expected_net_yield: float
    planes_booked: int
    chosen_options: Dict[int, Dict[str, int]]
    chosen_prices: Dict[int, Dict[str, float]]
    planned_sales: Dict[int, Dict[str, float]]
    solver_status: str


def _solve_cbc(prob: pulp.LpProblem) -> str:
    """Solve an LP/MILP problem silently using CBC and assert optimality."""
    solver = pulp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        raise RuntimeError(f"Optimization failed for {prob.name}: status={status}")
    return status


def _add_capacity_constraints(
    prob: pulp.LpProblem,
    tag: str,
    total_sales_expr: Dict[str, pulp.LpAffineExpression],
    n_var: pulp.LpVariable,
    data: YieldProblemData,
    transfer_mode: TransferMode,
    round_book_caps: bool = False,
    integer_transfers: bool = False,
) -> None:
    """Attach seat capacity and class-transfer constraints for one scenario leaf.

    Modes:
      - 'williams_book': Exact formulation from Williams (p. 339):
            u_c <= 0.1 * C_c, v_c <= 0.1 * C_c, sum(u_c) == sum(v_c)
      - 'per_fleet_adjacent': Strictly adjacent transfers (F<->B, B<->E)
            bounded by 0.1 * C_c * n.
    """
    r = data.transfer_limit_ratio
    var_cat = pulp.LpInteger if integer_transfers else pulp.LpContinuous

    if transfer_mode == "williams_book":
        u = {}
        v = {}
        for c in CLASSES:
            cap_limit = r * data.seat_capacity[c]
            if round_book_caps:
                cap_limit = float(round(cap_limit))
            u[c] = pulp.LpVariable(f"u_{tag}_{c}", lowBound=0, upBound=cap_limit, cat=var_cat)
            v[c] = pulp.LpVariable(f"v_{tag}_{c}", lowBound=0, upBound=cap_limit, cat=var_cat)
            prob += (
                total_sales_expr[c] + u[c] - v[c] - data.seat_capacity[c] * n_var <= 0,
                f"cap_{tag}_{c}",
            )
        prob += (
            pulp.lpSum(u[c] for c in CLASSES) - pulp.lpSum(v[c] for c in CLASSES) == 0,
            f"transfer_balance_{tag}",
        )

    elif transfer_mode == "per_fleet_adjacent":
        # Directed adjacent transfers: t_FB (First -> Business), etc.
        t_fb = pulp.LpVariable(f"t_FB_{tag}", lowBound=0, cat=var_cat)
        t_bf = pulp.LpVariable(f"t_BF_{tag}", lowBound=0, cat=var_cat)
        t_be = pulp.LpVariable(f"t_BE_{tag}", lowBound=0, cat=var_cat)
        t_eb = pulp.LpVariable(f"t_EB_{tag}", lowBound=0, cat=var_cat)

        # Outgoing transfer from each class <= 10% of that class's fleet capacity
        prob += (t_fb <= r * data.seat_capacity["First"] * n_var, f"tlim_F_{tag}")
        prob += (
            t_bf + t_be <= r * data.seat_capacity["Business"] * n_var,
            f"tlim_B_{tag}",
        )
        prob += (t_eb <= r * data.seat_capacity["Economy"] * n_var, f"tlim_E_{tag}")

        prob += (
            total_sales_expr["First"] <= data.seat_capacity["First"] * n_var - t_fb + t_bf,
            f"cap_{tag}_First",
        )
        prob += (
            total_sales_expr["Business"]
            <= data.seat_capacity["Business"] * n_var - t_bf - t_be + t_fb + t_eb,
            f"cap_{tag}_Business",
        )
        prob += (
            total_sales_expr["Economy"]
            <= data.seat_capacity["Economy"] * n_var - t_eb + t_be,
            f"cap_{tag}_Economy",
        )
    else:
        raise ValueError(f"Unknown transfer_mode: {transfer_mode}")

def solve_period_1(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> StageSolution:
    """Solve the full 3-stage stochastic MILP at the start of Period 1."""
    prob = pulp.LpProblem("Yield_Management_Period_1", pulp.LpMaximize)

    # Decision variables
    n = pulp.LpVariable("n_planes", lowBound=0, upBound=data.max_planes, cat=pulp.LpInteger)

    p1 = {
        (c, h): pulp.LpVariable(f"p1_{c}_{h}", cat=pulp.LpBinary)
        for c in CLASSES for h in OPTIONS
    }
    p2 = {
        (i, c, h): pulp.LpVariable(f"p2_{i}_{c}_{h}", cat=pulp.LpBinary)
        for i in SCENARIOS for c in CLASSES for h in OPTIONS
    }
    p3 = {
        (i, j, c, h): pulp.LpVariable(f"p3_{i}_{j}_{c}_{h}", cat=pulp.LpBinary)
        for i in SCENARIOS for j in SCENARIOS for c in CLASSES for h in OPTIONS
    }

    s1 = {
        (i, c, h): pulp.LpVariable(f"s1_{i}_{c}_{h}", lowBound=0)
        for i in SCENARIOS for c in CLASSES for h in OPTIONS
    }
    s2 = {
        (i, j, c, h): pulp.LpVariable(f"s2_{i}_{j}_{c}_{h}", lowBound=0)
        for i in SCENARIOS for j in SCENARIOS for c in CLASSES for h in OPTIONS
    }
    s3 = {
        (i, j, k, c, h): pulp.LpVariable(f"s3_{i}_{j}_{k}_{c}_{h}", lowBound=0)
        for i in SCENARIOS for j in SCENARIOS for k in SCENARIOS
        for c in CLASSES for h in OPTIONS
    }

    # Objective: Maximize expected revenue minus plane hire cost
    Q = data.scenario_probs
    P = data.prices
    expected_rev_1 = pulp.lpSum(
        Q[i] * P[1][c][h] * s1[i, c, h]
        for i in SCENARIOS for c in CLASSES for h in OPTIONS
    )
    expected_rev_2 = pulp.lpSum(
        Q[i] * Q[j] * P[2][c][h] * s2[i, j, c, h]
        for i in SCENARIOS for j in SCENARIOS for c in CLASSES for h in OPTIONS
    )
    expected_rev_3 = pulp.lpSum(
        Q[i] * Q[j] * Q[k] * P[3][c][h] * s3[i, j, k, c, h]
        for i in SCENARIOS for j in SCENARIOS for k in SCENARIOS
        for c in CLASSES for h in OPTIONS
    )
    prob += expected_rev_1 + expected_rev_2 + expected_rev_3 - data.plane_cost * n

    # Exactly one price option chosen per class at each decision node
    for c in CLASSES:
        prob += pulp.lpSum(p1[c, h] for h in OPTIONS) == 1
        for i in SCENARIOS:
            prob += pulp.lpSum(p2[i, c, h] for h in OPTIONS) == 1
            for j in SCENARIOS:
                prob += pulp.lpSum(p3[i, j, c, h] for h in OPTIONS) == 1

    # Sales bounded by forecast demand of the chosen price option
    D = data.forecast_demand
    for i in SCENARIOS:
        for c in CLASSES:
            for h in OPTIONS:
                prob += s1[i, c, h] <= D[1][i][c][h] * p1[c, h]
                for j in SCENARIOS:
                    prob += s2[i, j, c, h] <= D[2][j][c][h] * p2[i, c, h]
                    for k in SCENARIOS:
                        prob += s3[i, j, k, c, h] <= D[3][k][c][h] * p3[i, j, c, h]

    # Capacity and seat transfers across all 27 scenario paths (i, j, k)
    for i in SCENARIOS:
        for j in SCENARIOS:
            for k in SCENARIOS:
                sales_expr = {
                    c: (
                        pulp.lpSum(s1[i, c, h] for h in OPTIONS)
                        + pulp.lpSum(s2[i, j, c, h] for h in OPTIONS)
                        + pulp.lpSum(s3[i, j, k, c, h] for h in OPTIONS)
                    )
                    for c in CLASSES
                }
                _add_capacity_constraints(
                    prob, f"{i}{j}{k}", sales_expr, n, data, transfer_mode
                )

    status = _solve_cbc(prob)

    chosen_opt = {
        c: next(h for h in OPTIONS if pulp.value(p1[c, h]) > 0.5) for c in CLASSES
    }
    max_rec_sales = {
        c: max(float(pulp.value(s1[i, c, chosen_opt[c]])) for i in SCENARIOS)
        for c in CLASSES
    }

    return StageSolution(
        period=1,
        expected_net_yield=float(pulp.value(prob.objective)),
        planes_booked=int(round(pulp.value(n))),
        chosen_options=chosen_opt,
        chosen_prices={c: P[1][c][chosen_opt[c]] for c in CLASSES},
        max_recommended_sales=max_rec_sales,
        solver_status=status,
    )


def solve_period_2(
    data: YieldProblemData,
    committed_sales_p1: Dict[str, float],
    committed_rev_p1: float,
    transfer_mode: TransferMode = "williams_book",
) -> StageSolution:
    """Solve the 2-stage stochastic MILP at the start of Period 2 (with recourse)."""
    prob = pulp.LpProblem("Yield_Management_Period_2", pulp.LpMaximize)

    n = pulp.LpVariable("n_planes", lowBound=0, upBound=data.max_planes, cat=pulp.LpInteger)
    p2 = {
        (c, h): pulp.LpVariable(f"p2_{c}_{h}", cat=pulp.LpBinary)
        for c in CLASSES for h in OPTIONS
    }
    p3 = {
        (j, c, h): pulp.LpVariable(f"p3_{j}_{c}_{h}", cat=pulp.LpBinary)
        for j in SCENARIOS for c in CLASSES for h in OPTIONS
    }
    s2 = {
        (j, c, h): pulp.LpVariable(f"s2_{j}_{c}_{h}", lowBound=0)
        for j in SCENARIOS for c in CLASSES for h in OPTIONS
    }
    s3 = {
        (j, k, c, h): pulp.LpVariable(f"s3_{j}_{k}_{c}_{h}", lowBound=0)
        for j in SCENARIOS for k in SCENARIOS for c in CLASSES for h in OPTIONS
    }

    Q = data.scenario_probs
    P = data.prices
    D = data.forecast_demand

    prob += (
        committed_rev_p1
        + pulp.lpSum(
            Q[j] * P[2][c][h] * s2[j, c, h]
            for j in SCENARIOS for c in CLASSES for h in OPTIONS
        )
        + pulp.lpSum(
            Q[j] * Q[k] * P[3][c][h] * s3[j, k, c, h]
            for j in SCENARIOS for k in SCENARIOS for c in CLASSES for h in OPTIONS
        )
        - data.plane_cost * n
    )

    for c in CLASSES:
        prob += pulp.lpSum(p2[c, h] for h in OPTIONS) == 1
        for j in SCENARIOS:
            prob += pulp.lpSum(p3[j, c, h] for h in OPTIONS) == 1

    for j in SCENARIOS:
        for c in CLASSES:
            for h in OPTIONS:
                prob += s2[j, c, h] <= D[2][j][c][h] * p2[c, h]
                for k in SCENARIOS:
                    prob += s3[j, k, c, h] <= D[3][k][c][h] * p3[j, c, h]

    for j in SCENARIOS:
        for k in SCENARIOS:
            sales_expr = {
                c: (
                    committed_sales_p1[c]
                    + pulp.lpSum(s2[j, c, h] for h in OPTIONS)
                    + pulp.lpSum(s3[j, k, c, h] for h in OPTIONS)
                )
                for c in CLASSES
            }
            _add_capacity_constraints(prob, f"{j}{k}", sales_expr, n, data, transfer_mode)

    status = _solve_cbc(prob)

    chosen_opt = {
        c: next(h for h in OPTIONS if pulp.value(p2[c, h]) > 0.5) for c in CLASSES
    }
    max_rec_sales = {
        c: max(float(pulp.value(s2[j, c, chosen_opt[c]])) for j in SCENARIOS)
        for c in CLASSES
    }

    return StageSolution(
        period=2,
        expected_net_yield=float(pulp.value(prob.objective)),
        planes_booked=int(round(pulp.value(n))),
        chosen_options=chosen_opt,
        chosen_prices={c: P[2][c][chosen_opt[c]] for c in CLASSES},
        max_recommended_sales=max_rec_sales,
        solver_status=status,
    )


def solve_period_3(
    data: YieldProblemData,
    committed_sales_p12: Dict[str, float],
    committed_rev_p12: float,
    transfer_mode: TransferMode = "williams_book",
) -> StageSolution:
    """Solve the 1-stage stochastic MILP at the start of Period 3 (with recourse)."""
    prob = pulp.LpProblem("Yield_Management_Period_3", pulp.LpMaximize)

    n = pulp.LpVariable("n_planes", lowBound=0, upBound=data.max_planes, cat=pulp.LpInteger)
    p3 = {
        (c, h): pulp.LpVariable(f"p3_{c}_{h}", cat=pulp.LpBinary)
        for c in CLASSES for h in OPTIONS
    }
    s3 = {
        (k, c, h): pulp.LpVariable(f"s3_{k}_{c}_{h}", lowBound=0)
        for k in SCENARIOS for c in CLASSES for h in OPTIONS
    }

    Q = data.scenario_probs
    P = data.prices
    D = data.forecast_demand

    prob += (
        committed_rev_p12
        + pulp.lpSum(
            Q[k] * P[3][c][h] * s3[k, c, h]
            for k in SCENARIOS for c in CLASSES for h in OPTIONS
        )
        - data.plane_cost * n
    )

    for c in CLASSES:
        prob += pulp.lpSum(p3[c, h] for h in OPTIONS) == 1

    for k in SCENARIOS:
        for c in CLASSES:
            for h in OPTIONS:
                prob += s3[k, c, h] <= D[3][k][c][h] * p3[c, h]

    for k in SCENARIOS:
        sales_expr = {
            c: committed_sales_p12[c] + pulp.lpSum(s3[k, c, h] for h in OPTIONS)
            for c in CLASSES
        }
        _add_capacity_constraints(prob, f"{k}", sales_expr, n, data, transfer_mode)

    status = _solve_cbc(prob)

    chosen_opt = {
        c: next(h for h in OPTIONS if pulp.value(p3[c, h]) > 0.5) for c in CLASSES
    }
    max_rec_sales = {
        c: max(float(pulp.value(s3[k, c, chosen_opt[c]])) for k in SCENARIOS)
        for c in CLASSES
    }

    return StageSolution(
        period=3,
        expected_net_yield=float(pulp.value(prob.objective)),
        planes_booked=int(round(pulp.value(n))),
        chosen_options=chosen_opt,
        chosen_prices={c: P[3][c][chosen_opt[c]] for c in CLASSES},
        max_recommended_sales=max_rec_sales,
        solver_status=status,
    )


def solve_takeoff_allocation(
    data: YieldProblemData,
    committed_sales_p12: Dict[str, float],
    committed_rev_p12: float,
    chosen_options_p3: Dict[str, int],
    max_rec_sales_p3: Dict[str, float],
    transfer_mode: TransferMode = "williams_book",
    integer_seats: bool = True,
    fixed_planes: int | None = None,
) -> Tuple[float, int, Dict[str, float]]:
    """Compute final Period 3 realized sales and take-off yield given actual demand."""
    prob = pulp.LpProblem("Yield_Management_Takeoff", pulp.LpMaximize)

    if fixed_planes is not None:
        if not (0 <= fixed_planes <= data.max_planes):
            raise ValueError(
                f"fixed_planes must be in [0, {data.max_planes}], got {fixed_planes}"
            )
        n = pulp.LpVariable(
            "n_planes", lowBound=fixed_planes, upBound=fixed_planes, cat=pulp.LpInteger
        )
    else:
        n = pulp.LpVariable(
            "n_planes", lowBound=0, upBound=data.max_planes, cat=pulp.LpInteger
        )

    seat_cat = pulp.LpInteger if integer_seats else pulp.LpContinuous

    s3 = {}
    for c in CLASSES:
        opt = chosen_options_p3[c]
        realized_cap = min(data.actual_demand[3][c][opt], max_rec_sales_p3[c])
        if integer_seats:
            realized_cap = round(realized_cap)
        s3[c] = pulp.LpVariable(
            f"s3_final_{c}", lowBound=0, upBound=realized_cap, cat=seat_cat
        )

    prob += (
        committed_rev_p12
        + pulp.lpSum(data.prices[3][c][chosen_options_p3[c]] * s3[c] for c in CLASSES)
        - data.plane_cost * n
    )

    sales_expr = {c: committed_sales_p12[c] + s3[c] for c in CLASSES}
    _add_capacity_constraints(
        prob,
        "takeoff",
        sales_expr,
        n,
        data,
        transfer_mode,
        round_book_caps=integer_seats,
        integer_transfers=integer_seats,
    )

    _solve_cbc(prob)
    final_sales_p3 = {c: float(pulp.value(s3[c])) for c in CLASSES}
    return float(pulp.value(prob.objective)), int(round(pulp.value(n))), final_sales_p3


def solve_deterministic_expected_demand(
    data: YieldProblemData, transfer_mode: TransferMode = "williams_book"
) -> DeterministicPlan:
    """Solve the deterministic MILP using expected demand (without recourse)."""
    prob = pulp.LpProblem("Yield_Management_Deterministic", pulp.LpMaximize)

    n = pulp.LpVariable("n_planes", lowBound=0, upBound=data.max_planes, cat=pulp.LpInteger)
    p = {
        (t, c, h): pulp.LpVariable(f"p_{t}_{c}_{h}", cat=pulp.LpBinary)
        for t in PERIODS for c in CLASSES for h in OPTIONS
    }
    s = {
        (t, c, h): pulp.LpVariable(f"s_{t}_{c}_{h}", lowBound=0)
        for t in PERIODS for c in CLASSES for h in OPTIONS
    }

    prob += (
        pulp.lpSum(
            data.prices[t][c][h] * s[t, c, h]
            for t in PERIODS for c in CLASSES for h in OPTIONS
        )
        - data.plane_cost * n
    )

    for t in PERIODS:
        for c in CLASSES:
            prob += pulp.lpSum(p[t, c, h] for h in OPTIONS) == 1
            for h in OPTIONS:
                exp_d = data.expected_demand(t, c, h)
                prob += s[t, c, h] <= exp_d * p[t, c, h]

    sales_expr = {
        c: pulp.lpSum(s[t, c, h] for t in PERIODS for h in OPTIONS) for c in CLASSES
    }
    _add_capacity_constraints(prob, "det", sales_expr, n, data, transfer_mode)

    status = _solve_cbc(prob)

    chosen_options = {
        t: {c: next(h for h in OPTIONS if pulp.value(p[t, c, h]) > 0.5) for c in CLASSES}
        for t in PERIODS
    }
    chosen_prices = {
        t: {c: data.prices[t][c][chosen_options[t][c]] for c in CLASSES}
        for t in PERIODS
    }
    planned_sales = {
        t: {c: float(pulp.value(s[t, c, chosen_options[t][c]])) for c in CLASSES}
        for t in PERIODS
    }

    return DeterministicPlan(
        expected_net_yield=float(pulp.value(prob.objective)),
        planes_booked=int(round(pulp.value(n))),
        chosen_options=chosen_options,
        chosen_prices=chosen_prices,
        planned_sales=planned_sales,
        solver_status=status,
    )