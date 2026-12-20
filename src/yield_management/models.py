"""MILP formulations for multi-stage Stochastic and Deterministic Yield Management."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Tuple

import pulp

from .data import CLASSES, OPTIONS, PERIODS, SCENARIOS, YieldProblemData

TransferMode = Literal["williams_book", "fleet_scaled_only", "per_fleet_adjacent"]
CapRounding = Literal["none", "round", "floor"]


def round_half_up(value: float) -> int:
    """Standard half-up rounding (avoids Python's IEEE-754 banker's rounding)."""
    return int(math.floor(value + 0.5 + 1e-9))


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
    """Result of the expected-demand deterministic model."""

    expected_net_yield: float
    planes_booked: int
    chosen_options: Dict[int, Dict[str, int]]
    chosen_prices: Dict[int, Dict[str, float]]
    planned_sales: Dict[int, Dict[str, float]]
    solver_status: str


@dataclass(frozen=True)
class ModelDimensions:
    """Exact variable and constraint counts of a built LP/MILP model."""

    num_variables: int
    num_constraints: int


@dataclass(frozen=True)
class FleetBreakpointRow:
    """Analytical expected gross revenue and optimal cost interval for fleet size n."""

    planes: int
    expected_gross_revenue: float
    marginal_revenue: Optional[float]
    cost_min: float
    cost_max: Optional[float]


@dataclass(frozen=True)
class LPRelaxationReport:
    """Comparison between Period-1 MILP optimum and LP relaxation (Compact vs. Big-M)."""

    milp_optimum: float
    compact_lp_optimum: float
    bigm_lp_optimum: float
    compact_lp_planes: float
    integrality_gap_pct: float
    compact_dims: ModelDimensions
    bigm_dims: ModelDimensions


@dataclass(frozen=True)
class DualConstraintRow:
    """Shadow price (dual variable) and slack for a single LP constraint."""

    constraint_name: str
    shadow_price: float
    slack: float
    is_binding: bool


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
    cap_rounding: CapRounding = "none",
    integer_transfers: bool = False,
) -> None:
    """Attach seat capacity and class-transfer constraints for one scenario leaf.

    Modes:
      - 'williams_book': Exact formulation from Williams (p. 339):
            u_c <= 0.1 * C_c, v_c <= 0.1 * C_c, sum(u_c) == sum(v_c)
      - 'fleet_scaled_only': Ablation mode scaling book transfers to fleet capacity
            (u_c, v_c <= 0.1 * C_c * n, sum(u_c) == sum(v_c)) without adjacency.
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
            if cap_rounding == "round":
                cap_limit = float(round_half_up(cap_limit))
            elif cap_rounding == "floor":
                cap_limit = float(math.floor(cap_limit))
            elif cap_rounding != "none":
                raise ValueError(f"Unknown cap_rounding: {cap_rounding}")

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

    elif transfer_mode == "fleet_scaled_only":
        u = {}
        v = {}
        for c in CLASSES:
            u[c] = pulp.LpVariable(f"u_{tag}_{c}", lowBound=0, cat=var_cat)
            v[c] = pulp.LpVariable(f"v_{tag}_{c}", lowBound=0, cat=var_cat)
            prob += (u[c] <= r * data.seat_capacity[c] * n_var, f"ulim_{tag}_{c}")
            prob += (v[c] <= r * data.seat_capacity[c] * n_var, f"vlim_{tag}_{c}")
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


def _make_planes_var(
    data: YieldProblemData,
    fixed_planes: Optional[int],
    relax_integrality: bool = False,
) -> pulp.LpVariable:
    """Create the fleet variable n, optionally fixed or LP-relaxed."""
    cat = pulp.LpContinuous if relax_integrality else pulp.LpInteger
    if fixed_planes is not None:
        if not (0 <= fixed_planes <= data.max_planes):
            raise ValueError(
                f"fixed_planes must be in [0, {data.max_planes}], got {fixed_planes}"
            )
        return pulp.LpVariable(
            "n_planes", lowBound=fixed_planes, upBound=fixed_planes, cat=cat
        )
    return pulp.LpVariable("n_planes", lowBound=0, upBound=data.max_planes, cat=cat)


def build_period_1_model(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    include_big_m_revenue: bool = False,
    fixed_planes: Optional[int] = None,
    fixed_p1_options: Optional[Dict[str, int]] = None,
    fixed_all_price_options: Optional[Dict[int, Dict[str, int]]] = None,
    relax_integrality: bool = False,
) -> Tuple[pulp.LpProblem, Dict[str, Any]]:
    """Build the 3-stage stochastic MILP (or LP relaxation) at the start of Period 1.

    Setting `include_big_m_revenue=True` builds Williams's full printed formulation
    with 351 auxiliary revenue variables (r) and 702 Big-M constraints for exact
    equivalence verification.
    """
    name = (
        "Yield_Management_Period_1_BigM"
        if include_big_m_revenue
        else "Yield_Management_Period_1"
    )
    prob = pulp.LpProblem(name, pulp.LpMaximize)

    n = _make_planes_var(data, fixed_planes, relax_integrality=relax_integrality)

    p1_fix = fixed_all_price_options[1] if fixed_all_price_options else fixed_p1_options
    p2_fix = fixed_all_price_options[2] if fixed_all_price_options else None
    p3_fix = fixed_all_price_options[3] if fixed_all_price_options else None

    def _binary_var(vname: str, fixed_choice: Optional[int], opt: int) -> pulp.LpVariable:
        if fixed_choice is None:
            if relax_integrality:
                return pulp.LpVariable(vname, lowBound=0, upBound=1, cat=pulp.LpContinuous)
            return pulp.LpVariable(vname, cat=pulp.LpBinary)
        val = 1 if opt == fixed_choice else 0
        cat = pulp.LpContinuous if relax_integrality else pulp.LpInteger
        return pulp.LpVariable(vname, lowBound=val, upBound=val, cat=cat)

    p1 = {
        (c, h): _binary_var(f"p1_{c}_{h}", p1_fix[c] if p1_fix else None, h)
        for c in CLASSES for h in OPTIONS
    }
    p2 = {
        (i, c, h): _binary_var(f"p2_{i}_{c}_{h}", p2_fix[c] if p2_fix else None, h)
        for i in SCENARIOS for c in CLASSES for h in OPTIONS
    }
    p3 = {
        (i, j, c, h): _binary_var(f"p3_{i}_{j}_{c}_{h}", p3_fix[c] if p3_fix else None, h)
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

    Q = data.scenario_probs
    P = data.prices
    D = data.forecast_demand

    if include_big_m_revenue:
        r1 = {
            (i, c, h): pulp.LpVariable(f"r1_{i}_{c}_{h}", lowBound=0)
            for i in SCENARIOS for c in CLASSES for h in OPTIONS
        }
        r2 = {
            (i, j, c, h): pulp.LpVariable(f"r2_{i}_{j}_{c}_{h}", lowBound=0)
            for i in SCENARIOS for j in SCENARIOS for c in CLASSES for h in OPTIONS
        }
        r3 = {
            (i, j, k, c, h): pulp.LpVariable(f"r3_{i}_{j}_{k}_{c}_{h}", lowBound=0)
            for i in SCENARIOS for j in SCENARIOS for k in SCENARIOS
            for c in CLASSES for h in OPTIONS
        }
        expected_rev_1 = pulp.lpSum(
            Q[i] * r1[i, c, h] for i in SCENARIOS for c in CLASSES for h in OPTIONS
        )
        expected_rev_2 = pulp.lpSum(
            Q[i] * Q[j] * r2[i, j, c, h]
            for i in SCENARIOS for j in SCENARIOS for c in CLASSES for h in OPTIONS
        )
        expected_rev_3 = pulp.lpSum(
            Q[i] * Q[j] * Q[k] * r3[i, j, k, c, h]
            for i in SCENARIOS for j in SCENARIOS for k in SCENARIOS
            for c in CLASSES for h in OPTIONS
        )
        prob += expected_rev_1 + expected_rev_2 + expected_rev_3 - data.plane_cost * n

        # 702 Big-M revenue linearization constraints (2 per revenue variable)
        for i in SCENARIOS:
            for c in CLASSES:
                for h in OPTIONS:
                    prob += r1[i, c, h] <= P[1][c][h] * s1[i, c, h]
                    prob += (
                        r1[i, c, h]
                        >= P[1][c][h] * s1[i, c, h]
                        - P[1][c][h] * D[1][i][c][h] * (1 - p1[c, h])
                    )
                    for j in SCENARIOS:
                        prob += r2[i, j, c, h] <= P[2][c][h] * s2[i, j, c, h]
                        prob += (
                            r2[i, j, c, h]
                            >= P[2][c][h] * s2[i, j, c, h]
                            - P[2][c][h] * D[2][j][c][h] * (1 - p2[i, c, h])
                        )
                        for k in SCENARIOS:
                            prob += r3[i, j, k, c, h] <= P[3][c][h] * s3[i, j, k, c, h]
                            prob += (
                                r3[i, j, k, c, h]
                                >= P[3][c][h] * s3[i, j, k, c, h]
                                - P[3][c][h] * D[3][k][c][h] * (1 - p3[i, j, c, h])
                            )
    else:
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

    return prob, {"n": n, "p1": p1, "s1": s1}


def solve_period_1_with_dimensions(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    include_big_m_revenue: bool = False,
    fixed_planes: Optional[int] = None,
    fixed_p1_options: Optional[Dict[str, int]] = None,
    fixed_all_price_options: Optional[Dict[int, Dict[str, int]]] = None,
) -> Tuple[StageSolution, ModelDimensions]:
    """Solve Period 1 MILP and return both the solution and exact model dimensions."""
    prob, handles = build_period_1_model(
        data,
        transfer_mode=transfer_mode,
        include_big_m_revenue=include_big_m_revenue,
        fixed_planes=fixed_planes,
        fixed_p1_options=fixed_p1_options,
        fixed_all_price_options=fixed_all_price_options,
    )
    dims = ModelDimensions(
        num_variables=len(prob.variables()),
        num_constraints=len(prob.constraints),
    )
    status = _solve_cbc(prob)

    n = handles["n"]
    p1 = handles["p1"]
    s1 = handles["s1"]
    chosen_opt = {
        c: next(h for h in OPTIONS if pulp.value(p1[c, h]) > 0.5) for c in CLASSES
    }
    max_rec_sales = {
        c: max(float(pulp.value(s1[i, c, chosen_opt[c]])) for i in SCENARIOS)
        for c in CLASSES
    }

    sol = StageSolution(
        period=1,
        expected_net_yield=float(pulp.value(prob.objective)),
        planes_booked=int(round(pulp.value(n))),
        chosen_options=chosen_opt,
        chosen_prices={c: data.prices[1][c][chosen_opt[c]] for c in CLASSES},
        max_recommended_sales=max_rec_sales,
        solver_status=status,
    )
    return sol, dims


def solve_period_1(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    fixed_planes: Optional[int] = None,
    fixed_p1_options: Optional[Dict[str, int]] = None,
    fixed_all_price_options: Optional[Dict[int, Dict[str, int]]] = None,
) -> StageSolution:
    """Solve the full 3-stage stochastic MILP at the start of Period 1."""
    sol, _ = solve_period_1_with_dimensions(
        data,
        transfer_mode=transfer_mode,
        include_big_m_revenue=False,
        fixed_planes=fixed_planes,
        fixed_p1_options=fixed_p1_options,
        fixed_all_price_options=fixed_all_price_options,
    )
    return sol


def compute_fleet_breakpoints(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
) -> List[FleetBreakpointRow]:
    """Compute exact expected gross revenue R*_n and optimal cost intervals for n = 0..max_planes."""
    zero_cost_data = replace(data, plane_cost=0.0)
    revenues: List[float] = []
    for k in range(data.max_planes + 1):
        sol = solve_period_1(zero_cost_data, transfer_mode=transfer_mode, fixed_planes=k)
        revenues.append(sol.expected_net_yield)

    rows: List[FleetBreakpointRow] = []
    for k in range(data.max_planes + 1):
        marginal = None if k == 0 else revenues[k] - revenues[k - 1]
        # Exact upper-envelope optimality bounds for Z*(c) = max_n (R*_n - c * n)
        lower_candidates = [0.0] + [
            (revenues[j] - revenues[k]) / (j - k)
            for j in range(k + 1, data.max_planes + 1)
        ]
        cost_min = max(lower_candidates)
        if k == 0:
            cost_max: Optional[float] = None
        else:
            upper_candidates = [
                (revenues[k] - revenues[j]) / (k - j) for j in range(0, k)
            ]
            cost_max = min(upper_candidates)

        rows.append(
            FleetBreakpointRow(
                planes=k,
                expected_gross_revenue=revenues[k],
                marginal_revenue=marginal,
                cost_min=cost_min,
                cost_max=cost_max,
            )
        )
    return rows


def solve_period_2(
    data: YieldProblemData,
    committed_sales_p1: Dict[str, float],
    committed_rev_p1: float,
    transfer_mode: TransferMode = "williams_book",
) -> StageSolution:
    """Solve the 2-stage stochastic MILP at the start of Period 2 (with recourse)."""
    prob = pulp.LpProblem("Yield_Management_Period_2", pulp.LpMaximize)

    n = _make_planes_var(data, fixed_planes=None)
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

    n = _make_planes_var(data, fixed_planes=None)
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
    fixed_planes: Optional[int] = None,
    cap_rounding: Optional[CapRounding] = None,
) -> Tuple[float, int, Dict[str, float]]:
    """Compute final Period 3 realized sales and take-off yield given actual demand."""
    prob = pulp.LpProblem("Yield_Management_Takeoff", pulp.LpMaximize)
    n = _make_planes_var(data, fixed_planes=fixed_planes)

    seat_cat = pulp.LpInteger if integer_seats else pulp.LpContinuous
    effective_rounding: CapRounding = (
        cap_rounding if cap_rounding is not None else ("round" if integer_seats else "none")
    )

    s3 = {}
    for c in CLASSES:
        opt = chosen_options_p3[c]
        realized_cap = min(float(data.actual_demand[3][c][opt]), float(max_rec_sales_p3[c]))
        if integer_seats:
            realized_cap = float(round_half_up(realized_cap))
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
        cap_rounding=effective_rounding,
        integer_transfers=integer_seats,
    )

    _solve_cbc(prob)
    final_sales_p3 = {c: float(pulp.value(s3[c])) for c in CLASSES}
    return float(pulp.value(prob.objective)), int(round(pulp.value(n))), final_sales_p3


def solve_deterministic_expected_demand(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    start_period: int = 1,
    committed_sales: Optional[Dict[str, float]] = None,
    committed_rev: float = 0.0,
    round_expected_demand: bool = False,
) -> DeterministicPlan:
    """Solve the deterministic MILP using expected demand from `start_period` onward."""
    active_periods = [t for t in PERIODS if t >= start_period]
    base_sales = committed_sales if committed_sales is not None else {c: 0.0 for c in CLASSES}

    prob = pulp.LpProblem(f"Yield_Management_Deterministic_P{start_period}", pulp.LpMaximize)
    n = _make_planes_var(data, fixed_planes=None)

    p = {
        (t, c, h): pulp.LpVariable(f"p_{t}_{c}_{h}", cat=pulp.LpBinary)
        for t in active_periods for c in CLASSES for h in OPTIONS
    }
    s = {
        (t, c, h): pulp.LpVariable(f"s_{t}_{c}_{h}", lowBound=0)
        for t in active_periods for c in CLASSES for h in OPTIONS
    }

    prob += (
        committed_rev
        + pulp.lpSum(
            data.prices[t][c][h] * s[t, c, h]
            for t in active_periods for c in CLASSES for h in OPTIONS
        )
        - data.plane_cost * n
    )

    for t in active_periods:
        for c in CLASSES:
            prob += pulp.lpSum(p[t, c, h] for h in OPTIONS) == 1
            for h in OPTIONS:
                exp_d = data.expected_demand(t, c, h)
                if round_expected_demand:
                    exp_d = float(round_half_up(exp_d))
                prob += s[t, c, h] <= exp_d * p[t, c, h]

    sales_expr = {
        c: base_sales[c] + pulp.lpSum(s[t, c, h] for t in active_periods for h in OPTIONS)
        for c in CLASSES
    }
    _add_capacity_constraints(prob, f"det_p{start_period}", sales_expr, n, data, transfer_mode)

    status = _solve_cbc(prob)

    chosen_options = {
        t: {c: next(h for h in OPTIONS if pulp.value(p[t, c, h]) > 0.5) for c in CLASSES}
        for t in active_periods
    }
    chosen_prices = {
        t: {c: data.prices[t][c][chosen_options[t][c]] for c in CLASSES}
        for t in active_periods
    }
    planned_sales = {
        t: {c: float(pulp.value(s[t, c, chosen_options[t][c]])) for c in CLASSES}
        for t in active_periods
    }

    return DeterministicPlan(
        expected_net_yield=float(pulp.value(prob.objective)),
        planes_booked=int(round(pulp.value(n))),
        chosen_options=chosen_options,
        chosen_prices=chosen_prices,
        planned_sales=planned_sales,
        solver_status=status,
    )


def solve_perfect_information_hindsight(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    integer_seats: bool = False,
) -> Tuple[float, int, Dict[int, Dict[str, float]]]:
    """Hindsight upper bound: solve MILP with perfect foresight of Table 12.19 actual demand."""
    prob = pulp.LpProblem("Yield_Management_Perfect_Info", pulp.LpMaximize)
    n = _make_planes_var(data, fixed_planes=None)
    seat_cat = pulp.LpInteger if integer_seats else pulp.LpContinuous

    p = {
        (t, c, h): pulp.LpVariable(f"p_pi_{t}_{c}_{h}", cat=pulp.LpBinary)
        for t in PERIODS for c in CLASSES for h in OPTIONS
    }
    s = {
        (t, c, h): pulp.LpVariable(f"s_pi_{t}_{c}_{h}", lowBound=0, cat=seat_cat)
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
                prob += s[t, c, h] <= data.actual_demand[t][c][h] * p[t, c, h]

    sales_expr = {
        c: pulp.lpSum(s[t, c, h] for t in PERIODS for h in OPTIONS) for c in CLASSES
    }
    _add_capacity_constraints(
        prob,
        "pi",
        sales_expr,
        n,
        data,
        transfer_mode,
        cap_rounding="round" if integer_seats else "none",
        integer_transfers=integer_seats,
    )

    _solve_cbc(prob)
    realized = {
        t: {
            c: float(sum(pulp.value(s[t, c, h]) for h in OPTIONS))
            for c in CLASSES
        }
        for t in PERIODS
    }
    return float(pulp.value(prob.objective)), int(round(pulp.value(n))), realized


def analyze_period_1_lp_relaxation(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
) -> LPRelaxationReport:
    """Numerically verify identical LP relaxations (Compact vs. Big-M) and compute integrality gap."""
    milp_sol, compact_dims = solve_period_1_with_dimensions(
        data, transfer_mode=transfer_mode, include_big_m_revenue=False
    )

    prob_c, handles_c = build_period_1_model(
        data,
        transfer_mode=transfer_mode,
        include_big_m_revenue=False,
        relax_integrality=True,
    )
    if prob_c.isMIP():
        raise RuntimeError("Compact LP relaxation must not contain integer variables.")
    _solve_cbc(prob_c)
    compact_lp_opt = float(pulp.value(prob_c.objective))
    compact_lp_n = float(pulp.value(handles_c["n"]))

    prob_b, _ = build_period_1_model(
        data,
        transfer_mode=transfer_mode,
        include_big_m_revenue=True,
        relax_integrality=True,
    )
    bigm_dims = ModelDimensions(
        num_variables=len(prob_b.variables()),
        num_constraints=len(prob_b.constraints),
    )
    if prob_b.isMIP():
        raise RuntimeError("Big-M LP relaxation must not contain integer variables.")
    _solve_cbc(prob_b)
    bigm_lp_opt = float(pulp.value(prob_b.objective))

    gap_pct = (compact_lp_opt - milp_sol.expected_net_yield) / milp_sol.expected_net_yield * 100.0
    return LPRelaxationReport(
        milp_optimum=milp_sol.expected_net_yield,
        compact_lp_optimum=compact_lp_opt,
        bigm_lp_optimum=bigm_lp_opt,
        compact_lp_planes=compact_lp_n,
        integrality_gap_pct=gap_pct,
        compact_dims=compact_dims,
        bigm_dims=bigm_dims,
    )


def analyze_takeoff_duality(
    data: YieldProblemData,
    committed_sales_p12: Dict[str, float],
    committed_rev_p12: float,
    chosen_options_p3: Dict[str, int],
    max_rec_sales_p3: Dict[str, float],
    transfer_mode: TransferMode = "williams_book",
    fixed_planes: int = 3,
) -> Tuple[float, List[DualConstraintRow]]:
    """Solve the pure continuous Take-Off LP and extract exact shadow prices & slacks."""
    prob = pulp.LpProblem(f"Takeoff_Duality_{transfer_mode}", pulp.LpMaximize)
    r = data.transfer_limit_ratio
    n_val = float(fixed_planes)

    # All variables strictly continuous with explicit named upper-bound constraints
    # so CBC exposes every shadow price cleanly via constraint.pi.
    s3 = {c: pulp.LpVariable(f"s3_{c}", lowBound=0, cat=pulp.LpContinuous) for c in CLASSES}
    prob += (
        committed_rev_p12
        + pulp.lpSum(data.prices[3][c][chosen_options_p3[c]] * s3[c] for c in CLASSES)
        - data.plane_cost * n_val
    )

    for c in CLASSES:
        opt = chosen_options_p3[c]
        # Bound by true Week 3 market demand to avoid artificial primal degeneracy from Period-3 capacity caps.
        realized_cap = float(data.actual_demand[3][c][opt])
        prob += (s3[c] <= realized_cap, f"dem_W3_{c}")

    if transfer_mode in ("williams_book", "fleet_scaled_only"):
        scale = 1.0 if transfer_mode == "williams_book" else n_val
        u = {c: pulp.LpVariable(f"u_{c}", lowBound=0, cat=pulp.LpContinuous) for c in CLASSES}
        v = {c: pulp.LpVariable(f"v_{c}", lowBound=0, cat=pulp.LpContinuous) for c in CLASSES}
        for c in CLASSES:
            cap_lim = r * data.seat_capacity[c] * scale
            prob += (
                committed_sales_p12[c] + s3[c] + u[c] - v[c] <= data.seat_capacity[c] * n_val,
                f"cap_{c}",
            )
            prob += (u[c] <= cap_lim, f"ulim_{c}")
            prob += (v[c] <= cap_lim, f"vlim_{c}")
        prob += (
            pulp.lpSum(u[c] for c in CLASSES) - pulp.lpSum(v[c] for c in CLASSES) == 0,
            "transfer_balance",
        )
    elif transfer_mode == "per_fleet_adjacent":
        t_fb = pulp.LpVariable("t_FB", lowBound=0, cat=pulp.LpContinuous)
        t_bf = pulp.LpVariable("t_BF", lowBound=0, cat=pulp.LpContinuous)
        t_be = pulp.LpVariable("t_BE", lowBound=0, cat=pulp.LpContinuous)
        t_eb = pulp.LpVariable("t_EB", lowBound=0, cat=pulp.LpContinuous)

        prob += (
            committed_sales_p12["First"] + s3["First"] + t_fb - t_bf
            <= data.seat_capacity["First"] * n_val,
            "cap_First",
        )
        prob += (
            committed_sales_p12["Business"] + s3["Business"] + t_bf + t_be - t_fb - t_eb
            <= data.seat_capacity["Business"] * n_val,
            "cap_Business",
        )
        prob += (
            committed_sales_p12["Economy"] + s3["Economy"] + t_eb - t_be
            <= data.seat_capacity["Economy"] * n_val,
            "cap_Economy",
        )

        prob += (t_fb <= r * data.seat_capacity["First"] * n_val, "tlim_First")
        prob += (t_bf + t_be <= r * data.seat_capacity["Business"] * n_val, "tlim_Business")
        prob += (t_eb <= r * data.seat_capacity["Economy"] * n_val, "tlim_Economy")
    else:
        raise ValueError(f"Unknown transfer_mode: {transfer_mode}")

    if prob.isMIP():
        raise RuntimeError("Take-Off duality model must be a pure LP.")
    _solve_cbc(prob)

    rows: List[DualConstraintRow] = []
    for name, con in prob.constraints.items():
        pi_raw = 0.0 if con.pi is None else float(con.pi)
        pi_clean = 0.0 if abs(pi_raw) < 1e-7 else pi_raw
        # For <= constraints, pulp.value(con) = LHS - RHS <= 0, so physical slack = -value(con) >= 0.
        slack_raw = -float(pulp.value(con))
        slack_clean = 0.0 if abs(slack_raw) < 1e-7 else slack_raw
        rows.append(
            DualConstraintRow(
                constraint_name=name,
                shadow_price=pi_clean,
                slack=slack_clean,
                is_binding=abs(slack_clean) < 1e-5,
            )
        )

    return float(pulp.value(prob.objective)), rows