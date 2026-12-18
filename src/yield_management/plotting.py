"""Publication-quality plotting and sensitivity analysis for Yield Management.

Supports both 'light' (notebook/paper) and 'dark' (Bento slide deck) themes.
All axis bounds, labels, and sensitivity breakpoints are computed dynamically.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Literal, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .data import CLASSES, PERIODS, YieldProblemData
from .models import (
    DeterministicPlan,
    TransferMode,
    compute_fleet_breakpoints,
    solve_period_1,
)
from .simulation import RollingHorizonResult

ThemeName = Literal["light", "dark"]

_PALETTES: Dict[ThemeName, Dict[str, str]] = {
    "light": {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#FFFFFF",
        "text": "#1B2631",
        "muted": "#566573",
        "grid": "#BDC3C7",
        "spine": "#2C3E50",
        "base": "#BDC3C7",
        "det": "#C0392B",
        "book": "#2E86C1",
        "ext": "#1E8449",
        "step": "#D35400",
        "robust_fill": "#2E86C1",
        "edge": "#2C3E50",
        "legend_bg": "#FFFFFF",
    },
    "dark": {
        "fig_bg": "#181818",
        "ax_bg": "#181818",
        "text": "#F8FAFC",
        "muted": "#D1D5DB",
        "grid": "#4B5563",
        "spine": "#9CA3AF",
        "base": "#6B7280",
        "det": "#F9A8A8",       # Soft pink (template accent)
        "book": "#FA5B4E",      # Coral red (template primary)
        "ext": "#FFE07D",       # Warm yellow (template highlight)
        "step": "#FFE07D",      # Warm yellow step line
        "robust_fill": "#FFE07D",
        "edge": "#121212",
        "legend_bg": "#242424",
    },
}


def _apply_theme(theme: ThemeName) -> Dict[str, str]:
    """Configure matplotlib styling for the selected theme and return its palette."""
    pal = _PALETTES[theme]
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "axes.labelcolor": pal["text"],
            "axes.edgecolor": pal["spine"],
            "axes.facecolor": pal["ax_bg"],
            "figure.facecolor": pal["fig_bg"],
            "text.color": pal["text"],
            "xtick.color": pal["text"],
            "ytick.color": pal["text"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": pal["grid"],
            "grid.alpha": 0.30,
            "grid.linestyle": "--",
        }
    )
    return pal


def plot_model_comparison(
    det_realized_yield: float,
    book_res: RollingHorizonResult,
    ext_res: RollingHorizonResult,
    theme: ThemeName = "light",
) -> Figure:
    """Bar chart comparing realized take-off net yield across the three models."""
    pal = _apply_theme(theme)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))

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
    colors = [pal["det"], pal["book"], pal["ext"]]

    bars = ax.bar(labels, values, color=colors, width=0.50, edgecolor=pal["edge"], linewidth=1.0)
    ax.axhline(det_realized_yield, color=pal["det"], linestyle=":", linewidth=1.4, alpha=0.85)

    val_min, val_max = min(values), max(values)
    span = max(val_max - val_min, 10_000.0)
    y_low = max(0.0, val_min - 0.90 * span)
    y_high = val_max + 0.55 * span

    ax.set_ylabel("Realized Net Yield at Take-Off (£)")
    ax.set_title(
        f"Operational Performance Comparison ({book_res.final_planes} Planes, Take-Off)",
        pad=12,
    )
    ax.set_ylim(y_low, y_high)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))

    text_offset = 0.04 * (y_high - y_low)
    for idx, (bar, val) in enumerate(zip(bars, values)):
        if idx == 0:
            annotation = f"£{val:,.0f}\n(Static Baseline)"
        else:
            diff = val - det_realized_yield
            pct = (diff / det_realized_yield) * 100.0
            annotation = f"£{val:,.0f}\n(+£{diff:,.0f} | +{pct:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + text_offset * 0.65,
            annotation,
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10.5,
            color=pal["text"],
        )

    fig.tight_layout()
    return fig


def plot_recourse_evolution(
    det_plan: DeterministicPlan,
    det_realized_yield: float,
    book_res: RollingHorizonResult,
    ext_res: RollingHorizonResult,
    theme: ThemeName = "light",
) -> Figure:
    """Track how expected net yield updates weekly vs. static deterministic planning."""
    pal = _apply_theme(theme)
    fig, ax = plt.subplots(figsize=(9.6, 5.3))

    x_pos = [0, 1, 2, 3]
    x_labels = [
        "Start of Week 1\n(Expected)",
        "Start of Week 2\n(Recourse)",
        "Start of Week 3\n(Recourse)",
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
    det_series = [det_plan.expected_net_yield, det_realized_yield]

    ax.plot(
        x_pos, book_series, marker="o", linewidth=2.6, markersize=8.5,
        color=pal["book"], label="Stochastic + Recourse (Williams Book)",
    )
    ax.plot(
        x_pos, ext_series, marker="s", linewidth=2.6, markersize=8.5,
        color=pal["ext"], label="Stochastic + Recourse (Per-Fleet Extension)",
    )
    ax.plot(
        [0, 3], det_series,
        marker="^", linestyle="--", linewidth=2.2, markersize=8.5,
        color=pal["det"], label="Deterministic Plan (Planned W1 → Realized)",
    )

    book_offsets = [(8, -18), (0, -18), (4, -18), (-8, -19)]
    ext_offsets = [(8, -17), (-6, 11), (-14, 12), (-10, 11)]

    for (x, y), offset in zip(zip(x_pos, book_series), book_offsets):
        ax.annotate(
            f"£{y:,.0f}", (x, y), textcoords="offset points", xytext=offset,
            ha="center", fontsize=9.8, color=pal["book"], fontweight="bold",
        )
    for (x, y), offset in zip(zip(x_pos, ext_series), ext_offsets):
        ax.annotate(
            f"£{y:,.0f}", (x, y), textcoords="offset points", xytext=offset,
            ha="center", fontsize=9.8, color=pal["ext"], fontweight="bold",
        )

    ax.annotate(
        f"Planned: £{det_plan.expected_net_yield:,.0f}",
        (0, det_plan.expected_net_yield),
        textcoords="offset points", xytext=(10, 9), fontsize=9.5,
        color=pal["det"], fontweight="bold",
    )
    ax.annotate(
        f"Realized: £{det_realized_yield:,.0f}",
        (3, det_realized_yield),
        textcoords="offset points", xytext=(-10, -18), ha="right",
        fontsize=9.8, color=pal["det"], fontweight="bold",
    )

    all_vals = book_series + ext_series + det_series
    span = max(max(all_vals) - min(all_vals), 10_000.0)
    y_low = min(all_vals) - 0.25 * span
    y_high = max(all_vals) + 0.32 * span

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Net Yield (£)")
    ax.set_title("Weekly Recourse Trajectory vs. Deterministic Planning (Flaw of Averages)", pad=12)
    ax.set_ylim(y_low, y_high)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))

    leg = ax.legend(loc="upper left", frameon=True, facecolor=pal["legend_bg"], edgecolor=pal["grid"])
    for txt in leg.get_texts():
        txt.set_color(pal["text"])

    fig.tight_layout()
    return fig


def plot_seat_allocation(
    data: YieldProblemData,
    det_sales: Dict[int, Dict[str, float]],
    book_res: RollingHorizonResult,
    ext_res: RollingHorizonResult,
    theme: ThemeName = "light",
) -> Figure:
    """Compare physical fleet class capacity against realized seats sold."""
    pal = _apply_theme(theme)
    fig, ax = plt.subplots(figsize=(9.6, 5.2))

    n_planes = book_res.final_planes
    base_caps = [data.seat_capacity[c] * n_planes for c in CLASSES]
    det_totals = [sum(det_sales[t][c] for t in PERIODS) for c in CLASSES]
    book_totals = [sum(book_res.realized_sales[t][c] for t in PERIODS) for c in CLASSES]
    ext_totals = [sum(ext_res.realized_sales[t][c] for t in PERIODS) for c in CLASSES]

    total_cap = int(sum(base_caps))
    det_sum = int(round(sum(det_totals)))
    book_sum = int(round(sum(book_totals)))
    ext_sum = int(round(sum(ext_totals)))

    x_base = list(range(len(CLASSES)))
    w = 0.20

    series = [
        (f"Base Capacity ({n_planes} Planes)", base_caps, pal["base"], -1.5 * w),
        (f"Deterministic ({det_sum} / {total_cap})", det_totals, pal["det"], -0.5 * w),
        (f"Stochastic Book ({book_sum} / {total_cap})", book_totals, pal["book"], 0.5 * w),
        (f"Per-Fleet Ext. ({ext_sum} / {total_cap})", ext_totals, pal["ext"], 1.5 * w),
    ]

    max_bar = max(max(vals) for _, vals, _, _ in series)
    for label, vals, color, offset in series:
        positions = [x + offset for x in x_base]
        bars = ax.bar(
            positions, vals, width=w, label=label, color=color,
            edgecolor=pal["edge"], linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015 * max_bar,
                f"{int(round(val))}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=pal["text"],
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"{c} Class" for c in CLASSES])
    ax.set_ylabel(f"Seats Sold Across {n_planes} Planes")
    ax.set_title("Final Seat Allocation & Upward Capacity Reallocation (E → B → F)", pad=12)
    ax.set_ylim(0, max_bar * 1.24)

    leg = ax.legend(
        loc="upper left", ncol=2, frameon=True,
        facecolor=pal["legend_bg"], edgecolor=pal["grid"],
    )
    for txt in leg.get_texts():
        txt.set_color(pal["text"])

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
    precomputed: Optional[Tuple[List[float], List[float], List[int]]] = None,
    theme: ThemeName = "light",
) -> Figure:
    """Exact dual-axis sensitivity plot derived from analytical fleet revenues R*_n."""
    pal = _apply_theme(theme)
    bp_rows = compute_fleet_breakpoints(data, transfer_mode=transfer_mode)
    # Keep only regimes that are optimal on a non-empty cost interval
    active_rows = [
        row for row in bp_rows if row.cost_max is None or row.cost_min <= row.cost_max + 1e-6
    ]
    active_rows.sort(key=lambda r: r.cost_min)

    highest_bp = max((r.cost_max for r in active_rows if r.cost_max is not None), default=130_000.0)
    c_max_plot = max(highest_bp * 1.08, data.plane_cost * 1.5)
    if precomputed is not None and precomputed[0]:
        c_max_plot = max(c_max_plot, max(precomputed[0]))

    # Build exact piecewise-linear yield curve Z*(c) and exact step curve n*(c)
    curve_c_k: List[float] = []
    curve_y_k: List[float] = []
    step_c_k: List[float] = []
    step_n: List[int] = []

    current_row = None
    for row in active_rows:
        c_start = row.cost_min
        c_end = row.cost_max if row.cost_max is not None else c_max_plot
        if c_start <= data.plane_cost <= c_end + 1e-6:
            current_row = row

        y_start = row.expected_gross_revenue - row.planes * c_start
        y_end = row.expected_gross_revenue - row.planes * c_end

        if not curve_c_k or abs(curve_c_k[-1] - c_start / 1_000.0) > 1e-6:
            curve_c_k.append(c_start / 1_000.0)
            curve_y_k.append(y_start / 1_000.0)
        curve_c_k.append(c_end / 1_000.0)
        curve_y_k.append(y_end / 1_000.0)

        step_c_k.extend([c_start / 1_000.0, c_end / 1_000.0])
        step_n.extend([row.planes, row.planes])

    fig, ax1 = plt.subplots(figsize=(9.6, 5.3))
    y_max_k = max(curve_y_k) if curve_y_k else 1.0

    # Dynamically shade the exact robustness band for the current plane cost
    if current_row is not None and current_row.cost_max is not None:
        low_k = current_row.cost_min / 1_000.0
        high_k = current_row.cost_max / 1_000.0
        ax1.axvspan(low_k, high_k, color=pal["robust_fill"], alpha=0.11, zorder=0)
        ax1.text(
            0.5 * (low_k + high_k),
            y_max_k * 0.87,
            f"Robust Zone (n* = {current_row.planes})\n£{low_k:.1f}k – £{high_k:.1f}k",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=pal["step"],
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=pal["legend_bg"],
                edgecolor=pal["step"],
                alpha=0.92,
            ),
        )

    line1 = ax1.plot(
        curve_c_k, curve_y_k, linewidth=2.6, color=pal["book"],
        label="Exact Period 1 Expected Net Yield Z*(c) (£k)",
    )
    # Mark exact analytical breakpoints on Z*(c)
    bp_x = [r.cost_max / 1_000.0 for r in active_rows if r.cost_max is not None]
    bp_y = [
        (r.expected_gross_revenue - r.planes * r.cost_max) / 1_000.0
        for r in active_rows if r.cost_max is not None
    ]
    ax1.scatter(bp_x, bp_y, color=pal["book"], edgecolor=pal["edge"], s=42, zorder=4)

    curr_c_k = data.plane_cost / 1_000.0
    curr_y_k = (
        (current_row.expected_gross_revenue - current_row.planes * data.plane_cost) / 1_000.0
        if current_row is not None
        else solve_period_1(data, transfer_mode=transfer_mode).expected_net_yield / 1_000.0
    )
    ax1.axvline(curr_c_k, color=pal["det"], linestyle="--", linewidth=1.6)
    ax1.scatter([curr_c_k], [curr_y_k], color=pal["det"], s=58, zorder=5)
    ax1.annotate(
        f"Current Cost\n(£{curr_c_k:.0f}k / plane)",
        xy=(curr_c_k, curr_y_k),
        xytext=(curr_c_k + 6.0, curr_y_k + 0.14 * y_max_k),
        fontsize=9.5,
        fontweight="bold",
        color=pal["det"],
        arrowprops=dict(arrowstyle="->", color=pal["det"], lw=1.3),
    )

    ax1.set_xlabel("Plane Hire Cost c (£ Thousands per Plane)")
    ax1.set_ylabel("Expected Net Yield Z*(c) (£ Thousands)", color=pal["book"])
    ax1.tick_params(axis="y", labelcolor=pal["book"])
    ax1.set_xlim(0, c_max_plot / 1_000.0)
    ax1.set_ylim(0, y_max_k * 1.08)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(pal["step"])
    ax2.grid(False)
    line2 = ax2.plot(
        step_c_k, step_n, linewidth=2.6, linestyle="-",
        color=pal["step"], label="Exact Optimal Fleet Size (n*)",
    )
    ax2.set_ylabel("Optimal Number of Planes (n*)", color=pal["step"])
    ax2.tick_params(axis="y", labelcolor=pal["step"])
    ax2.set_yticks(range(0, data.max_planes + 1))
    ax2.set_ylim(-0.25, data.max_planes + 0.55)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    leg = ax1.legend(
        lines, labels, loc="upper right", frameon=True,
        facecolor=pal["legend_bg"], edgecolor=pal["grid"],
    )
    for txt in leg.get_texts():
        txt.set_color(pal["text"])

    ax1.set_title(f"Parametric Sensitivity Analysis: Plane Hire Cost ({transfer_mode})", pad=12)
    fig.tight_layout()
    return fig