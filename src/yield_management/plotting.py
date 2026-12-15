"""Publication-quality plotting and sensitivity analysis for Yield Management."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .data import CLASSES, PERIODS, YieldProblemData
from .models import DeterministicPlan, TransferMode, solve_period_1
from .simulation import RollingHorizonResult


def _apply_clean_style() -> None:
    """Configure a consistent, slide-ready matplotlib style."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_model_comparison(
    det_realized_yield: float,
    book_res: RollingHorizonResult,
    ext_res: RollingHorizonResult,
) -> Figure:
    """Bar chart comparing realized take-off net yield across the three models."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(9, 5.2))

    labels = [
        "Deterministic\n(Expected Demand,\nNo Recourse)",
        "Stochastic + Recourse\n(Williams Book Model)",
        "Stochastic + Recourse\n(Per-Fleet Adjacent\nExtension)",
    ]
    values = [
        det_realized_yield,
        book_res.final_net_yield_integer_seats,
        ext_res.final_net_yield_integer_seats,
    ]
    colors = ["#7F8C8D", "#2E86C1", "#1E8449"]

    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor="#2C3E50", linewidth=0.9)
    ax.axhline(det_realized_yield, color="#7F8C8D", linestyle=":", linewidth=1.3)

    ax.set_ylabel("Realized Net Yield at Take-Off (£)")
    ax.set_title("Operational Performance Comparison: Value of Stochastic Recourse")
    ax.set_ylim(160_000, max(values) * 1.045)

    for idx, (bar, val) in enumerate(zip(bars, values)):
        if idx == 0:
            annotation = f"£{val:,.0f}\n(Baseline)"
        else:
            diff = val - det_realized_yield
            pct = (diff / det_realized_yield) * 100.0
            annotation = f"£{val:,.0f}\n(+£{diff:,.0f} | +{pct:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1_200,
            annotation,
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    fig.tight_layout()
    return fig


def plot_recourse_evolution(
    det_plan: DeterministicPlan,
    det_realized_yield: float,
    book_res: RollingHorizonResult,
    ext_res: RollingHorizonResult,
) -> Figure:
    """Track how expected net yield updates weekly as demand uncertainty resolves."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    x_pos = [0, 1, 2, 3]
    x_labels = [
        "Start of Week 1\n(Expected)",
        "Start of Week 2\n(Recourse Update)",
        "Start of Week 3\n(Recourse Update)",
        "Take-Off\n(Realized)",
    ]

    book_series = [
        book_res.stage_solutions[1].expected_net_yield,
        book_res.stage_solutions[2].expected_net_yield,
        book_res.stage_solutions[3].expected_net_yield,
        book_res.final_net_yield_integer_seats,
    ]
    ext_series = [
        ext_res.stage_solutions[1].expected_net_yield,
        ext_res.stage_solutions[2].expected_net_yield,
        ext_res.stage_solutions[3].expected_net_yield,
        ext_res.final_net_yield_integer_seats,
    ]

    ax.plot(
        x_pos, book_series, marker="o", linewidth=2.5, markersize=8,
        color="#2E86C1", label="Stochastic + Recourse (Williams Book)",
    )
    ax.plot(
        x_pos, ext_series, marker="s", linewidth=2.5, markersize=8,
        color="#1E8449", label="Stochastic + Recourse (Per-Fleet Extension)",
    )
    # Show deterministic optimism gap: planned at W1 vs realized at Take-Off
    ax.plot(
        [0, 3], [det_plan.expected_net_yield, det_realized_yield],
        marker="^", linestyle="--", linewidth=2.0, markersize=8,
        color="#C0392B", label="Deterministic Plan (Planned W1 → Actual Take-Off)",
    )

    for x, y in zip(x_pos, book_series):
        ax.annotate(f"£{y:,.0f}", (x, y), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9.5, color="#1B4F72", fontweight="bold")
    for x, y in zip(x_pos, ext_series):
        ax.annotate(f"£{y:,.0f}", (x, y), textcoords="offset points", xytext=(-14, 12),
                    ha="center", fontsize=9.5, color="#145A32", fontweight="bold")

    ax.annotate(
        f"Planned: £{det_plan.expected_net_yield:,.0f}",
        (0, det_plan.expected_net_yield),
        textcoords="offset points", xytext=(14, 7), fontsize=9, color="#922B21",
    )
    ax.annotate(
        f"Realized: £{det_realized_yield:,.0f}",
        (3, det_realized_yield),
        textcoords="offset points", xytext=(-10, -16), ha="right",
        fontsize=9.5, color="#922B21", fontweight="bold",
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Net Yield (£)")
    ax.set_title("Weekly Recourse Trajectory vs. Deterministic Optimism Trap")
    ax.set_ylim(165_000, 198_000)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    return fig


def plot_seat_allocation(
    data: YieldProblemData,
    det_sales: Dict[int, Dict[str, float]],
    book_res: RollingHorizonResult,
    ext_res: RollingHorizonResult,
) -> Figure:
    """Compare physical 3-plane class capacity against realized seats sold."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    n_planes = book_res.final_planes
    base_caps = [data.seat_capacity[c] * n_planes for c in CLASSES]
    det_totals = [sum(det_sales[t][c] for t in PERIODS) for c in CLASSES]
    book_totals = [sum(book_res.realized_sales[t][c] for t in PERIODS) for c in CLASSES]
    ext_totals = [sum(ext_res.realized_sales[t][c] for t in PERIODS) for c in CLASSES]

    x_base = list(range(len(CLASSES)))
    w = 0.20

    series = [
        ("Base Capacity (3 Planes)", base_caps, "#BDC3C7", -1.5 * w),
        ("Deterministic", det_totals, "#E74C3C", -0.5 * w),
        ("Stochastic (Book)", book_totals, "#2E86C1", 0.5 * w),
        ("Stochastic (Per-Fleet Ext.)", ext_totals, "#1E8449", 1.5 * w),
    ]

    for label, vals, color, offset in series:
        positions = [x + offset for x in x_base]
        bars = ax.bar(positions, vals, width=w, label=label, color=color, edgecolor="#2C3E50", linewidth=0.7)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.8,
                f"{int(round(val))}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"{c} Class" for c in CLASSES])
    ax.set_ylabel("Number of Seats (Total Across 3 Planes)")
    ax.set_title("Final Seat Allocation & Upward Capacity Reallocation (E → B → F)")
    ax.set_ylim(0, 162)
    ax.legend(loc="upper left", ncol=2, frameon=True)

    fig.tight_layout()
    return fig


def run_plane_cost_sensitivity(
    data: YieldProblemData,
    costs: List[float],
    transfer_mode: TransferMode = "williams_book",
) -> Tuple[List[float], List[float], List[int]]:
    """Sweep plane hire cost and solve Period 1 MILP for each cost level."""
    expected_yields: List[float] = []
    optimal_planes: List[int] = []

    for cost in costs:
        modified_data = replace(data, plane_cost=float(cost))
        sol = solve_period_1(modified_data, transfer_mode=transfer_mode)
        expected_yields.append(sol.expected_net_yield)
        optimal_planes.append(sol.planes_booked)

    return costs, expected_yields, optimal_planes


def plot_plane_cost_sensitivity(
    data: YieldProblemData,
    transfer_mode: TransferMode = "williams_book",
    precomputed: Tuple[List[float], List[float], List[int]] | None = None,
) -> Figure:
    """Dual-axis sensitivity plot: Expected Net Yield and Optimal Fleet Size vs. Plane Cost."""
    _apply_clean_style()
    if precomputed is None:
        sweep_costs = [float(c) for c in range(10_000, 115_000, 5_000)]
        costs, yields, planes = run_plane_cost_sensitivity(
            data, sweep_costs, transfer_mode=transfer_mode
        )
    else:
        costs, yields, planes = precomputed

    costs_k = [c / 1_000.0 for c in costs]
    yields_k = [y / 1_000.0 for y in yields]

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2))

    line1 = ax1.plot(
        costs_k, yields_k, marker="o", linewidth=2.4, color="#2E86C1",
        label="Period 1 Expected Net Yield (£k)",
    )
    ax1.axvline(50.0, color="#7F8C8D", linestyle="--", linewidth=1.4)
    ax1.text(
        51.2, max(yields_k) * 0.92, "Current Cost\n(£50k / plane)",
        fontsize=9.5, color="#566573",
    )

    ax1.set_xlabel("Plane Hire Cost (£ Thousands per Plane)")
    ax1.set_ylabel("Expected Net Yield (£ Thousands)", color="#2E86C1")
    ax1.tick_params(axis="y", labelcolor="#2E86C1")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    line2 = ax2.step(
        costs_k, planes, where="mid", linewidth=2.4, linestyle="-",
        color="#D35400", label="Optimal Fleet Size (n*)",
    )
    ax2.set_ylabel("Optimal Number of Planes (n*)", color="#D35400")
    ax2.tick_params(axis="y", labelcolor="#D35400")
    ax2.set_yticks(range(0, data.max_planes + 1))
    ax2.set_ylim(0, data.max_planes + 0.5)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)
    ax1.set_title(f"Sensitivity Analysis: Impact of Plane Hire Cost ({transfer_mode})")

    fig.tight_layout()
    return fig