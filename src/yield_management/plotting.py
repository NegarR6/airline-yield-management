"""Publication-quality plotting and sensitivity analysis for Yield Management.

Supports both 'light' (notebook/paper) and 'dark' (Bento slide deck) themes.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Literal, Tuple

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .data import CLASSES, PERIODS, YieldProblemData
from .models import DeterministicPlan, TransferMode, solve_period_1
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

    ax.set_ylabel("Realized Net Yield at Take-Off (£)")
    ax.set_title("Operational Performance Comparison (3 Planes, Take-Off)", pad=12)
    ax.set_ylim(160_000, max(values) * 1.055)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))

    for idx, (bar, val) in enumerate(zip(bars, values)):
        if idx == 0:
            annotation = f"£{val:,.0f}\n(Baseline)"
        else:
            diff = val - det_realized_yield
            pct = (diff / det_realized_yield) * 100.0
            annotation = f"£{val:,.0f}\n(+£{diff:,.0f} | +{pct:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1_100,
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
    """Track how expected net yield updates weekly as demand uncertainty resolves."""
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

    ax.plot(
        x_pos, book_series, marker="o", linewidth=2.6, markersize=8.5,
        color=pal["book"], label="Stochastic + Recourse (Williams Book)",
    )
    ax.plot(
        x_pos, ext_series, marker="s", linewidth=2.6, markersize=8.5,
        color=pal["ext"], label="Stochastic + Recourse (Per-Fleet Extension)",
    )
    ax.plot(
        [0, 3], [det_plan.expected_net_yield, det_realized_yield],
        marker="^", linestyle="--", linewidth=2.2, markersize=8.5,
        color=pal["det"], label="Deterministic Plan (Planned W1 → Realized)",
    )

    # Non-overlapping label offsets per point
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

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Net Yield (£)")
    ax.set_title("Weekly Recourse Trajectory vs. Deterministic Optimism Trap", pad=12)
    ax.set_ylim(164_000, 198_000)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))

    leg = ax.legend(loc="lower left", frameon=True, facecolor=pal["legend_bg"], edgecolor=pal["grid"])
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
    """Compare physical 3-plane class capacity against realized seats sold."""
    pal = _apply_theme(theme)
    fig, ax = plt.subplots(figsize=(9.6, 5.2))

    n_planes = book_res.final_planes
    base_caps = [data.seat_capacity[c] * n_planes for c in CLASSES]
    det_totals = [sum(det_sales[t][c] for t in PERIODS) for c in CLASSES]
    book_totals = [sum(book_res.realized_sales[t][c] for t in PERIODS) for c in CLASSES]
    ext_totals = [sum(ext_res.realized_sales[t][c] for t in PERIODS) for c in CLASSES]

    x_base = list(range(len(CLASSES)))
    w = 0.20

    series = [
        ("Base Capacity (3 Planes)", base_caps, pal["base"], -1.5 * w),
        ("Deterministic (361 / 366)", det_totals, pal["det"], -0.5 * w),
        ("Stochastic Book (366 / 366)", book_totals, pal["book"], 0.5 * w),
        ("Per-Fleet Ext. (366 / 366)", ext_totals, pal["ext"], 1.5 * w),
    ]

    for label, vals, color, offset in series:
        positions = [x + offset for x in x_base]
        bars = ax.bar(
            positions, vals, width=w, label=label, color=color,
            edgecolor=pal["edge"], linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2.2,
                f"{int(round(val))}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=pal["text"],
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"{c} Class" for c in CLASSES])
    ax.set_ylabel("Seats Sold Across 3 Planes")
    ax.set_title("Final Seat Allocation & Upward Capacity Reallocation (E → B → F)", pad=12)
    ax.set_ylim(0, 172)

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
    precomputed: Tuple[List[float], List[float], List[int]] | None = None,
    theme: ThemeName = "light",
) -> Figure:
    """Dual-axis sensitivity plot with highlighted n*=3 robustness zone."""
    pal = _apply_theme(theme)
    if precomputed is None:
        sweep_costs = [float(c) for c in range(10_000, 140_000, 5_000)]
        costs, yields, planes = run_plane_cost_sensitivity(
            data, sweep_costs, transfer_mode=transfer_mode
        )
    else:
        costs, yields, planes = precomputed

    costs_k = [c / 1_000.0 for c in costs]
    yields_k = [y / 1_000.0 for y in yields]

    fig, ax1 = plt.subplots(figsize=(9.6, 5.3))

    # Highlight exact analytical robustness band for n* = 3 (williams_book: £38.65k - £83.02k)
    if transfer_mode == "williams_book":
        ax1.axvspan(38.648, 83.017, color=pal["robust_fill"], alpha=0.10, zorder=0)
        ax1.text(
            60.8, max(yields_k) * 0.90,
            "Robust Zone (n* = 3)\n£38.6k – £83.0k",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=pal["step"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor=pal["legend_bg"], edgecolor=pal["step"], alpha=0.9),
        )

    line1 = ax1.plot(
        costs_k, yields_k, marker="o", linewidth=2.5, markersize=6,
        color=pal["book"], label="Period 1 Expected Net Yield (£k)",
    )
    ax1.axvline(50.0, color=pal["det"], linestyle="--", linewidth=1.6)
    ax1.annotate(
        "Current Cost\n(£50k / plane)",
        xy=(50.0, 169.544),
        xytext=(54.5, 212.0),
        fontsize=9.5, fontweight="bold", color=pal["det"],
        arrowprops=dict(arrowstyle="->", color=pal["det"], lw=1.3),
    )

    ax1.set_xlabel("Plane Hire Cost c (£ Thousands per Plane)")
    ax1.set_ylabel("Expected Net Yield Z*(c) (£ Thousands)", color=pal["book"])
    ax1.tick_params(axis="y", labelcolor=pal["book"])
    ax1.set_ylim(0, max(yields_k) * 1.08)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(pal["step"])
    ax2.grid(False)
    line2 = ax2.step(
        costs_k, planes, where="mid", linewidth=2.6, linestyle="-",
        color=pal["step"], label="Optimal Fleet Size (n*)",
    )
    ax2.set_ylabel("Optimal Number of Planes (n*)", color=pal["step"])
    ax2.tick_params(axis="y", labelcolor=pal["step"])
    ax2.set_yticks(range(0, data.max_planes + 1))
    ax2.set_ylim(-0.2, data.max_planes + 0.5)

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