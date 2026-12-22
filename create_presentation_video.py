"""Generate a silent, presentation-ready animation (MP4 or GIF) using
Matplotlib FuncAnimation for the Airline Yield Management Stochastic MILP project
(Williams, 5th ed., Sections 12.24-14.24).

Usage (Windows PowerShell with .venv active):
    python create_presentation_video.py                  # Auto MP4 (if ffmpeg) else GIF
    python create_presentation_video.py --format mp4     # Silent HD 1280x720 MP4 (requires ffmpeg)
    python create_presentation_video.py --format gif     # Silent GIF via PillowWriter (no ffmpeg needed)
    python create_presentation_video.py --theme light    # White academic report theme
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


# =============================================================================
# Verified Numerical Results (src/yield_management/models.py & simulation.py)
# =============================================================================
WEEKS_X = np.array([0.0, 1.0, 2.0, 3.0])
WEEKS_LABELS = [
    "Start of Week 1\n(Expected)",
    "Start of Week 2\n(Recourse)",
    "Start of Week 3\n(Recourse)",
    "Take-Off\n(Realized)",
]

# Scene 2: Weekly Net Yield Trajectories (£)
DET_X = np.array([0.0, 3.0])
DET_Y = np.array([180309.0, 174760.0])  # Planned W1 -> Realized (98.6% LF)
BOOK_Y = np.array([169544.0, 172969.0, 176392.0, 184780.0])  # Williams Book (100% LF)
EXT_Y = np.array([176259.0, 180009.0, 182210.0, 191160.0])   # Per-Fleet Adjacent (100% LF)

# Scene 3: Seat Allocation Across 3 Planes (366 Seats)
CLASSES = ["First Class", "Business Class", "Economy Class"]
BASE_CAP = np.array([111.0, 114.0, 141.0])
BOOK_SEATS = np.array([115.0, 115.0, 136.0])
EXT_SEATS = np.array([120.0, 119.0, 127.0])

# Scene 4: Exact Analytical Breakpoints (Period 1 Expected Gross Revenue R*_n, £)
R_STAR = np.array([0.0, 129788.8, 236526.9, 319543.6, 358191.7, 364835.5, 365100.0])
BREAKPOINT_COSTS = np.array([0.0, 264.5, 6643.8, 38648.1, 83016.7, 106738.1, 129788.8, 140000.0])
BREAKPOINT_NS = [6, 5, 4, 3, 2, 1, 0]

# Precomputed Scene 4 exact curves
C_GRID_GBP = np.linspace(0.0, 140000.0, 281)
N_ARR = np.arange(7, dtype=float)
Z_GRID_K = np.max(R_STAR[:, None] - N_ARR[:, None] * C_GRID_GBP[None, :], axis=0) / 1000.0
BP_Z_K = np.max(R_STAR[:, None] - N_ARR[:, None] * BREAKPOINT_COSTS[1:-1][None, :], axis=0) / 1000.0
STEP_X: list[float] = []
STEP_Y: list[int] = []
for _idx, _n_val in enumerate(BREAKPOINT_NS):
    STEP_X.extend([BREAKPOINT_COSTS[_idx] / 1000.0, BREAKPOINT_COSTS[_idx + 1] / 1000.0])
    STEP_Y.extend([_n_val, _n_val])


def get_palette(theme: str) -> dict[str, str]:
    if theme == "light":
        return {
            "bg": "#FFFFFF",
            "card": "#F8FAFC",
            "border": "#CBD5E1",
            "text": "#0F172A",
            "muted": "#475569",
            "grid": "#E2E8F0",
            "gold": "#D97706",
            "coral": "#DC2626",
            "sky": "#0284C7",
            "green": "#16A34A",
            "purple": "#7C3AED",
            "robust_fill": "#FEF08A",
            "ghost": "#94A3B8",
        }
    return {
        "bg": "#111318",
        "card": "#1A1D24",
        "border": "#2D3340",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "grid": "#262B36",
        "gold": "#E5B85B",
        "coral": "#E85D4F",
        "sky": "#38BDF8",
        "green": "#22C55E",
        "purple": "#A855F7",
        "robust_fill": "#E5B85B",
        "ghost": "#64748B",
    }


def ease_out_cubic(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 3 * t * t - 2 * t * t * t


def eval_sensitivity(cost_gbp: float) -> tuple[float, int]:
    """Return exact (Z*(c), n*(c)) for plane hire cost c in GBP."""
    vals = R_STAR - N_ARR * cost_gbp
    best_n = int(np.argmax(vals))
    return max(0.0, float(vals[best_n])), best_n


def draw_header(fig, scene_idx: int, title: str, subtitle: str, pal: dict[str, str], progress: float) -> None:
    """Draw consistent top header bar and bottom progress bar."""
    fig.text(
        0.04, 0.94, f"SCENE {scene_idx} / 4",
        color=pal["coral"], fontsize=9.5, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=pal["card"], edgecolor=pal["coral"], lw=1.2),
    )
    fig.text(
        0.155, 0.94, title,
        color=pal["gold"], fontsize=14.5, fontweight="bold", ha="left", va="center",
    )
    fig.text(
        0.04, 0.885, subtitle,
        color=pal["muted"], fontsize=9.2, ha="left", va="center",
    )
    bar_ax = fig.add_axes([0.04, 0.025, 0.92, 0.012])
    bar_ax.set_xlim(0, 1)
    bar_ax.set_ylim(0, 1)
    bar_ax.axis("off")
    bar_ax.add_patch(Rectangle((0, 0), 1.0, 1.0, facecolor=pal["card"], edgecolor="none"))
    bar_ax.add_patch(Rectangle((0, 0), progress, 1.0, facecolor=pal["gold"], edgecolor="none"))


# =============================================================================
# Scene 1: 27-Scenario Alternating Decision Tree & Non-Anticipativity
# =============================================================================
def draw_scene_1(fig, local_t: float, global_prog: float, pal: dict[str, str]) -> None:
    draw_header(
        fig, 1,
        "Multi-Stage Stochastic MILP: 27-Scenario Alternating Tree",
        "Compact Exact Equivalent: 982 -> 631 vars (-35.7%) | 1,200 -> 498 cons (-58.5%) | LP Bound: £172,928.67 (Gap 2.00%)",
        pal, global_prog,
    )
    ax = fig.add_axes([0.03, 0.07, 0.94, 0.78])
    ax.set_facecolor(pal["bg"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ys = [90, 74, 58, 42, 26, 11]
    scen_colors = {1: pal["coral"], 2: pal["sky"], 3: pal["green"]}

    leaves_x = np.linspace(4, 96, 27)
    p3_x = [leaves_x[g * 3 + 1] for g in range(9)]
    p2_x = [p3_x[i * 3 + 1] for i in range(3)]
    root_x = 50.0

    rev_l1 = ease_out_cubic(local_t / 0.16)
    rev_l2 = ease_out_cubic((local_t - 0.14) / 0.18)
    rev_l3 = ease_out_cubic((local_t - 0.30) / 0.22)
    na_hl = ease_in_out((local_t - 0.56) / 0.18)

    def is_na(i_idx: int) -> bool:
        return na_hl > 0.05 and i_idx == 1

    # Level 0 -> 1 -> 2
    if rev_l1 > 0:
        for i in range(3):
            hi = is_na(i)
            ec, lw = (pal["gold"], 2.6) if hi else (pal["border"], 1.5)
            ax.plot([root_x, root_x + (p2_x[i] - root_x) * rev_l1],
                    [ys[0] - 2.5, ys[0] + (ys[1] - ys[0]) * rev_l1], color=ec, lw=lw, zorder=1)
            if rev_l1 > 0.65:
                ax.plot([p2_x[i], p2_x[i]], [ys[1] - 2.2, ys[2] + 2.5], color=ec, lw=lw, zorder=1)

    # Level 2 -> 3 -> 4
    if rev_l2 > 0:
        for g in range(9):
            i = g // 3
            hi = is_na(i)
            ec, lw = (pal["gold"], 2.2) if hi else (pal["border"], 1.2)
            ax.plot([p2_x[i], p2_x[i] + (p3_x[g] - p2_x[i]) * rev_l2],
                    [ys[2] - 2.5, ys[2] + (ys[3] - ys[2]) * rev_l2], color=ec, lw=lw, zorder=1)
            if rev_l2 > 0.65:
                ax.plot([p3_x[g], p3_x[g]], [ys[3] - 1.8, ys[4] + 2.2], color=ec, lw=lw, zorder=1)

    # Level 4 -> 5
    if rev_l3 > 0:
        for idx in range(27):
            g, i = idx // 3, idx // 9
            hi = is_na(i)
            ec, lw = (pal["gold"], 1.9) if hi else (pal["border"], 1.0)
            ax.plot([p3_x[g], p3_x[g] + (leaves_x[idx] - p3_x[g]) * rev_l3],
                    [ys[4] - 2.2, ys[4] + (ys[5] - ys[4]) * rev_l3], color=ec, lw=lw, zorder=1)

    # Root P1
    ax.add_patch(FancyBboxPatch((root_x - 4.4, ys[0] - 3.0), 8.8, 6.0, boxstyle="round,pad=0.4",
                                facecolor=pal["gold"], edgecolor=pal["text"], lw=1.6, zorder=4))
    ax.text(root_x, ys[0], "P1 & n*", color="#111318", fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=5)

    # Level 1 & 2 nodes
    if rev_l1 > 0.55:
        for i in range(3):
            hi = is_na(i)
            ax.scatter([p2_x[i]], [ys[1]], s=280 if hi else 210, color=scen_colors[i + 1],
                       edgecolors=pal["gold"] if hi else pal["text"], linewidths=2.0 if hi else 1.2, zorder=4)
            ax.text(p2_x[i], ys[1], f"i{i+1}", color="#111318", fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=5)
            ax.add_patch(FancyBboxPatch((p2_x[i] - 3.0, ys[2] - 2.6), 6.0, 5.2, boxstyle="round,pad=0.3",
                                        facecolor=pal["purple"] if hi else pal["gold"], edgecolor=pal["text"], lw=1.4, zorder=4))
            ax.text(p2_x[i], ys[2], "P2", color="#FFFFFF" if hi else "#111318", fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=5)

    # Level 3 & 4 nodes
    if rev_l2 > 0.55:
        for g in range(9):
            i, j = g // 3, (g % 3) + 1
            hi = is_na(i)
            ax.scatter([p3_x[g]], [ys[3]], s=150 if hi else 115, color=scen_colors[j],
                       edgecolors=pal["gold"] if hi else pal["text"], linewidths=1.5 if hi else 1.0, zorder=4)
            ax.text(p3_x[g], ys[3], f"j{j}", color="#111318", fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=5)
            ax.add_patch(FancyBboxPatch((p3_x[g] - 1.9, ys[4] - 2.1), 3.8, 4.2, boxstyle="round,pad=0.2",
                                        facecolor=pal["gold"], edgecolor=pal["text"], lw=1.0, zorder=4))
            ax.text(p3_x[g], ys[4], "P3", color="#111318", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=5)

    # Level 5 leaves
    if rev_l3 > 0.55:
        for idx in range(27):
            i, k = idx // 9, (idx % 3) + 1
            hi = is_na(i)
            ax.scatter([leaves_x[idx]], [ys[5]], s=105 if hi else 68,
                       color=pal["purple"] if hi else scen_colors[k],
                       edgecolors=pal["gold"] if hi else pal["text"], linewidths=1.4 if hi else 0.8, zorder=4)
            ax.text(leaves_x[idx], ys[5], f"k{k}", color="#FFFFFF" if hi else "#111318",
                    fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(2.5, 96, "[Square] Fare Decision   |   (Red) Low Q1=0.1   (Blue) Normal Q2=0.7   (Green) High Q3=0.2",
            color=pal["muted"], fontsize=8.0, ha="left", va="center")
    ax.text(97.5, 96, "3 x 3 x 3 = 27 Paths | P(i,j,k) = Qi·Qj·Qk",
            color=pal["gold"], fontsize=8.3, fontweight="bold", ha="right", va="center")

    if na_hl > 0.15:
        ax.text(
            50.0, 2.2,
            "Non-Anticipativity Lock on P2(i2): 1 shared Week-2 fare across 9 future paths | Stage-1 VSS = £0 | Price Recourse = £2,380",
            color=pal["text"], fontsize=8.4, fontweight="bold", ha="center", va="center", alpha=na_hl,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=pal["card"], edgecolor=pal["purple"], lw=1.5),
        )


# =============================================================================
# Scene 2: Weekly Recourse Trajectory vs. Flaw of Averages
# =============================================================================
def draw_scene_2(fig, local_t: float, global_prog: float, pal: dict[str, str]) -> None:
    draw_header(
        fig, 2,
        "Weekly Recourse Trajectory vs. Deterministic Planning (Flaw of Averages)",
        "Rolling-Horizon Re-Optimization (Williams Table 12.19) | Static Deterministic: 98.6% LF (-£5,549 gap) vs. 100% LF Stochastic",
        pal, global_prog,
    )
    ax = fig.add_axes([0.11, 0.14, 0.84, 0.68])
    ax.set_facecolor(pal["card"])
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(pal["border"])

    ax.set_xlim(-0.25, 3.38)
    ax.set_ylim(164000, 198000)
    ax.set_xticks(WEEKS_X)
    ax.set_xticklabels(WEEKS_LABELS, color=pal["text"], fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Net Yield (£)", color=pal["text"], fontsize=10.0, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{int(x):,}"))
    ax.tick_params(axis="y", colors=pal["muted"], labelsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.35, color=pal["grid"])

    x_prog = 3.0 * ease_in_out(local_t / 0.72)

    def clip_polyline(xs: np.ndarray, ys: np.ndarray, x_max: float):
        out_x, out_y = [xs[0]], [ys[0]]
        for k in range(1, len(xs)):
            if xs[k] <= x_max:
                out_x.append(xs[k])
                out_y.append(ys[k])
            else:
                if xs[k - 1] < x_max:
                    frac = (x_max - xs[k - 1]) / (xs[k] - xs[k - 1])
                    out_x.append(x_max)
                    out_y.append(ys[k - 1] + frac * (ys[k] - ys[k - 1]))
                break
        return np.array(out_x), np.array(out_y)

    # 1. Deterministic Plan
    dx, dy = clip_polyline(DET_X, DET_Y, x_prog)
    ax.plot(dx, dy, color=pal["coral"], linestyle="--", lw=2.8, alpha=0.85, label="Deterministic Plan (Planned W1 -> Realized)")
    ax.scatter([0.0], [DET_Y[0]], color=pal["coral"], marker="^", s=90, zorder=5)
    ax.text(0.08, DET_Y[0] + 1100, "Planned: £180,309", color=pal["coral"], fontsize=8.8, fontweight="bold")
    if x_prog >= 2.98:
        ax.scatter([3.0], [DET_Y[1]], color=pal["coral"], marker="^", s=105, zorder=5)
        ax.text(2.96, DET_Y[1] - 2400, "Realized: £174,760\n(98.6% LF | -£5,549 gap)",
                color=pal["coral"], fontsize=8.5, fontweight="bold", ha="right", va="top")

    # 2. Williams Book
    bx, by = clip_polyline(WEEKS_X, BOOK_Y, x_prog)
    ax.plot(bx, by, color=pal["sky"], lw=3.2, label="Stochastic + Recourse (Williams Book)")
    for k in range(4):
        if WEEKS_X[k] <= x_prog + 1e-6:
            ax.scatter([WEEKS_X[k]], [BOOK_Y[k]], color=pal["sky"], marker="o", s=90, edgecolors=pal["bg"], lw=1.4, zorder=5)
            lbl = f"£{int(BOOK_Y[k]):,}" if k < 3 else "£184,780 (+5.7%)"
            ax.text(WEEKS_X[k], BOOK_Y[k] - 2450, lbl, color=pal["sky"], fontsize=8.6, fontweight="bold", ha="center")

    # 3. Per-Fleet Adjacent
    ex, ey = clip_polyline(WEEKS_X, EXT_Y, x_prog)
    ax.plot(ex, ey, color=pal["green"], lw=3.4, label="Stochastic + Recourse (Per-Fleet Adjacent)")
    for k in range(4):
        if WEEKS_X[k] <= x_prog + 1e-6:
            ax.scatter([WEEKS_X[k]], [EXT_Y[k]], color=pal["green"], marker="s", s=90, edgecolors=pal["bg"], lw=1.4, zorder=5)
            y_off = -2400 if k == 0 else 1400
            lbl = f"£{int(EXT_Y[k]):,}" if k < 3 else "£191,160 (+9.4%)"
            ax.text(WEEKS_X[k], EXT_Y[k] + y_off, lbl, color=pal["green"], fontsize=8.8, fontweight="bold", ha="center")

    if local_t > 0.76:
        al = ease_out_cubic((local_t - 0.76) / 0.16)
        ax.annotate(
            "+£16,400\n(+9.4%)",
            xy=(3.15, 191160), xytext=(3.15, 182500),
            color=pal["gold"], fontsize=9.0, fontweight="bold", ha="center", va="center", alpha=al,
            arrowprops=dict(arrowstyle="<->", color=pal["gold"], lw=2.0),
        )

    leg = ax.legend(loc="upper left", facecolor=pal["bg"], edgecolor=pal["border"], fontsize=8.6, framealpha=0.95)
    for text in leg.get_texts():
        text.set_color(pal["text"])


# =============================================================================
# Scene 3: Upward Cabin Capacity Reallocation (E -> B -> F, 3 Planes = 366 Seats)
# =============================================================================
def draw_scene_3(fig, local_t: float, global_prog: float, pal: dict[str, str]) -> None:
    draw_header(
        fig, 3,
        "Upward Cabin Capacity Reallocation (E -> B -> F | 3 Planes = 366 Seats)",
        "Ablation Result: Fleet-Scaling (0.1·Cc·n) drives +£6,380 gain (+3.5% vs. Book), while Adjacency blocks direct E -> F transfers",
        pal, global_prog,
    )
    ax = fig.add_axes([0.10, 0.14, 0.85, 0.68])
    ax.set_facecolor(pal["card"])
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(pal["border"])

    x = np.arange(3)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 182)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, color=pal["text"], fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Seats Allocated Across 3 Planes", color=pal["text"], fontsize=10.0, fontweight="bold")
    ax.tick_params(axis="y", colors=pal["muted"], labelsize=9.2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, color=pal["grid"])

    if local_t < 0.45:
        p = ease_in_out(local_t / 0.36)
        curr = BASE_CAP + (BOOK_SEATS - BASE_CAP) * p
        stage_title = "Williams Book Model (Single-Plane Cap 4/4/5) | Take-Off Net Yield: £184,780"
        bar_color = pal["sky"]
        eb_txt, bf_txt = "E -> B: 5 seats", "B -> F: 4 seats"
        show_arrows = p > 0.55
        arrow_alpha = ease_out_cubic((p - 0.55) / 0.45)
        bottom_note = "Book Model Dual Explanation: 0.3 x £700 (vlim_First) + 0.3 x £320 (ulim_Eco) = +£306 rounding effect"
    else:
        p = ease_in_out((local_t - 0.45) / 0.36)
        curr = BOOK_SEATS + (EXT_SEATS - BOOK_SEATS) * p
        stage_title = "Per-Fleet Adjacent Extension (0.1·Cc·n) | Take-Off Net Yield: £191,160 (+£6,380)"
        bar_color = pal["green"]
        eb_txt, bf_txt = "E -> B: 14 seats", "B -> F: 9 seats"
        show_arrows = p > 0.40
        arrow_alpha = ease_out_cubic((p - 0.40) / 0.60)
        bottom_note = "Week 3 Algebraic Gain vs. Book: (+5 x £1,500) + (+4 x £800) - (9 x £480) = +£6,380 | First Class Demand 100% (120/120)"

    ax.bar(x - 0.19, BASE_CAP, width=0.34, color=pal["ghost"], alpha=0.38, edgecolor=pal["muted"], lw=1.3,
           label="Base Physical Capacity (111 / 114 / 141)")
    for i, val in enumerate(BASE_CAP):
        ax.text(x[i] - 0.19, val + 3, f"{int(val)}", color=pal["muted"], fontsize=9.2, fontweight="bold", ha="center")

    ax.bar(x + 0.19, curr, width=0.34, color=bar_color, edgecolor=pal["text"], lw=1.3,
           label="Optimized Allocation (100% Load Factor)")
    for i, val in enumerate(curr):
        diff = int(round(val - BASE_CAP[i]))
        diff_str = f" ({diff:+d})" if diff != 0 else ""
        diff_col = pal["gold"] if diff > 0 else (pal["coral"] if diff < 0 else pal["text"])
        ax.text(x[i] + 0.19, val + 3, f"{int(round(val))}{diff_str}", color=diff_col, fontsize=10.0, fontweight="bold", ha="center")

    ax.text(
        1.0, 170, stage_title,
        color=pal["text"], fontsize=9.6, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=pal["bg"], edgecolor=bar_color, lw=1.5),
    )

    if show_arrows:
        arr_eb = FancyArrowPatch((2.15, 148), (1.22, 136), connectionstyle="arc3,rad=0.25",
                                 arrowstyle="->,head_width=5,head_length=7", color=pal["gold"], lw=2.5, alpha=arrow_alpha)
        arr_bf = FancyArrowPatch((1.15, 136), (0.22, 137), connectionstyle="arc3,rad=0.25",
                                 arrowstyle="->,head_width=5,head_length=7", color=pal["gold"], lw=2.5, alpha=arrow_alpha)
        ax.add_patch(arr_eb)
        ax.add_patch(arr_bf)
        ax.text(1.72, 155, eb_txt, color=pal["gold"], fontsize=9.0, fontweight="bold", ha="center", alpha=arrow_alpha)
        ax.text(0.68, 150, bf_txt, color=pal["gold"], fontsize=9.0, fontweight="bold", ha="center", alpha=arrow_alpha)

    fig.text(0.50, 0.065, bottom_note, color=pal["muted"], fontsize=8.8, fontweight="bold", ha="center", va="center")

    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), facecolor=pal["bg"], edgecolor=pal["border"], fontsize=8.4)
    for text in leg.get_texts():
        text.set_color(pal["text"])


# =============================================================================
# Scene 4: Exact Parametric Fleet-Cost Sensitivity Z*(c) & n*(c)
# =============================================================================
def draw_scene_4(fig, local_t: float, global_prog: float, pal: dict[str, str]) -> None:
    draw_header(
        fig, 4,
        "Exact Parametric Fleet-Cost Sensitivity: Z*(c) & Robust Zone (n* = 3)",
        "Z*(c) = max_n (R*_n - c·n) is Convex & Piecewise-Linear | n* = 3 Planes Robust Across £38,648 – £83,017 (-22.7% to +66.0%)",
        pal, global_prog,
    )
    ax1 = fig.add_axes([0.10, 0.14, 0.78, 0.68])
    ax1.set_facecolor(pal["card"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["left"].set_color(pal["border"])
    ax1.spines["bottom"].set_color(pal["border"])

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(pal["gold"])

    ax1.set_xlim(0, 140)
    ax1.set_ylim(-5, 395)
    ax2.set_ylim(-0.2, 6.6)

    ax1.set_xlabel("Plane Hire Cost c (£ Thousands per Plane)", color=pal["text"], fontsize=10.0, fontweight="bold")
    ax1.set_ylabel("Expected Period-1 Net Yield Z*(c) (£k)", color=pal["sky"], fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Exact Optimal Fleet Size n*(c)", color=pal["gold"], fontsize=9.8, fontweight="bold")
    ax1.tick_params(axis="x", colors=pal["muted"], labelsize=9.2)
    ax1.tick_params(axis="y", colors=pal["sky"], labelsize=9.2)
    ax2.tick_params(axis="y", colors=pal["gold"], labelsize=9.2)
    ax2.set_yticks(range(7))
    ax1.grid(True, linestyle="--", alpha=0.35, color=pal["grid"])

    ax1.axvspan(38.6481, 83.0167, color=pal["robust_fill"], alpha=0.14, zorder=0)
    ax1.text(60.8, 352, "Robust Zone (n* = 3)\n£38.6k – £83.0k",
             color=pal["gold"], fontsize=9.2, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.35", facecolor=pal["bg"], edgecolor=pal["gold"], lw=1.3))

    ax1.plot(C_GRID_GBP / 1000.0, Z_GRID_K, color=pal["sky"], lw=3.0)
    ax1.scatter(BREAKPOINT_COSTS[1:-1] / 1000.0, BP_Z_K, color=pal["bg"], edgecolors=pal["sky"], s=50, lw=2.0, zorder=5)
    ax2.plot(STEP_X, STEP_Y, color=pal["gold"], lw=2.8)

    if local_t <= 0.62:
        curr_c = 140000.0 * ease_in_out(local_t / 0.62)
    elif local_t <= 0.85:
        curr_c = 140000.0 + (50000.0 - 140000.0) * ease_in_out((local_t - 0.62) / 0.23)
    else:
        curr_c = 50000.0

    curr_z, curr_n = eval_sensitivity(curr_c)
    ax1.axvline(curr_c / 1000.0, color=pal["coral"], linestyle="--", lw=2.0, zorder=6)
    ax1.scatter([curr_c / 1000.0], [curr_z / 1000.0], color=pal["coral"], edgecolors=pal["text"], s=100, lw=1.8, zorder=7)
    ax2.scatter([curr_c / 1000.0], [curr_n], color=pal["gold"], edgecolors=pal["text"], s=85, lw=1.8, zorder=7)

    is_current = abs(curr_c - 50000.0) < 500.0 and local_t > 0.80
    badge_edge = pal["green"] if is_current else pal["coral"]
    status_line = "CURRENT COST (£50k/plane)" if is_current else "LIVE COST SWEEP"
    kpi_text = (
        f"{status_line}\n"
        f"Hire Cost c = £{curr_c:,.0f}\n"
        f"Optimal Fleet n* = {curr_n} planes\n"
        f"Expected Yield Z* = £{curr_z:,.0f}"
    )
    ax1.text(
        136.5, 365, kpi_text,
        color=pal["text"], fontsize=8.8, fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=pal["bg"], edgecolor=badge_edge, lw=1.7),
        zorder=8,
    )

    fig.text(
        0.50, 0.055,
        "Verified via PuLP/CBC & 11/11 Automated pytest Checks | Marginal Revenue Diminishes Strictly: £129,789 (n=1) -> £264 (n=6)",
        color=pal["muted"], fontsize=8.6, fontweight="bold", ha="center", va="center",
    )


def build_animation(
    theme: str = "dark",
    fmt: str = "auto",
    fps: int | None = None,
    dpi: int | None = None,
    output: str | None = None,
) -> Path:
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if fmt == "auto":
        fmt = "mp4" if has_ffmpeg else "gif"
    if fmt == "mp4" and not has_ffmpeg:
        print("[Info] ffmpeg was not found on PATH; falling back to silent GIF via PillowWriter.")
        fmt = "gif"

    if fps is None:
        fps = 24 if fmt == "mp4" else 10
    if dpi is None:
        dpi = 128 if fmt == "mp4" else 90  # 1280x720 (HD) for MP4, 900x506 for GIF

    pal = get_palette(theme)
    durations = [4.5, 5.0, 5.0, 5.5]  # Total = 20s
    total_sec = sum(durations)
    scene_frames = [int(round(d * fps)) for d in durations]
    cum_frames = np.cumsum([0] + scene_frames)
    total_frames = int(cum_frames[-1])

    fig = plt.figure(figsize=(10.0, 5.625), dpi=dpi, facecolor=pal["bg"])

    def update(frame: int):
        fig.clf()
        fig.patch.set_facecolor(pal["bg"])
        global_prog = (frame + 1) / total_frames

        if frame < cum_frames[1]:
            local_t = (frame - cum_frames[0]) / max(1, scene_frames[0] - 1)
            draw_scene_1(fig, local_t, global_prog, pal)
        elif frame < cum_frames[2]:
            local_t = (frame - cum_frames[1]) / max(1, scene_frames[1] - 1)
            draw_scene_2(fig, local_t, global_prog, pal)
        elif frame < cum_frames[3]:
            local_t = (frame - cum_frames[2]) / max(1, scene_frames[2] - 1)
            draw_scene_3(fig, local_t, global_prog, pal)
        else:
            local_t = (frame - cum_frames[3]) / max(1, scene_frames[3] - 1)
            draw_scene_4(fig, local_t, global_prog, pal)

    anim = FuncAnimation(fig, update, frames=total_frames, interval=1000 / fps, blit=False)

    out_path = Path(output) if output else Path(f"airline_yield_animation.{fmt}")
    if fmt == "mp4":
        writer = FFMpegWriter(fps=fps, bitrate=2400, extra_args=["-pix_fmt", "yuv420p"])
        anim.save(str(out_path), writer=writer, dpi=dpi)
    else:
        writer = PillowWriter(fps=fps)
        anim.save(str(out_path), writer=writer, dpi=dpi)

    plt.close(fig)
    print(f"Saved silent animation ({total_sec:.1f}s, {total_frames} frames @ {fps} fps): {out_path.resolve()}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate silent Airline Yield Management presentation video/GIF.")
    parser.add_argument("--format", choices=["auto", "mp4", "gif"], default="auto", help="Output format (default: auto)")
    parser.add_argument("--theme", choices=["dark", "light"], default="dark", help="Color theme (dark or light)")
    parser.add_argument("--fps", type=int, default=None, help="Frames per second (default: 24 mp4 / 10 gif)")
    parser.add_argument("--dpi", type=int, default=None, help="Resolution DPI (default: 128 mp4 / 90 gif)")
    parser.add_argument("--output", type=str, default=None, help="Custom output filename")
    args = parser.parse_args()
    build_animation(theme=args.theme, fmt=args.format, fps=args.fps, dpi=args.dpi, output=args.output)


if __name__ == "__main__":
    main()
