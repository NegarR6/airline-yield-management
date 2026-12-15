"""Generate light (notebook/report) and dark (slide deck) 300-DPI figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

from src.yield_management.data import load_williams_data
from src.yield_management.plotting import (
    ThemeName,
    plot_model_comparison,
    plot_plane_cost_sensitivity,
    plot_recourse_evolution,
    plot_seat_allocation,
    run_plane_cost_sensitivity,
)
from src.yield_management.simulation import (
    evaluate_deterministic_against_actual,
    run_rolling_horizon_stochastic,
)


def main() -> None:
    data = load_williams_data()
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")
    det_plan, det_sales, det_net = evaluate_deterministic_against_actual(
        data, transfer_mode="williams_book"
    )

    sweep_costs = [float(c) for c in range(10_000, 140_000, 5_000)]
    sweep_results = run_plane_cost_sensitivity(data, sweep_costs, transfer_mode="williams_book")

    targets: list[tuple[ThemeName, Path]] = [
        ("light", Path("outputs/figures")),
        ("dark", Path("outputs/figures_dark")),
    ]

    for theme, out_dir in targets:
        out_dir.mkdir(parents=True, exist_ok=True)
        figures = {
            "01_model_comparison.png": plot_model_comparison(det_net, book_res, ext_res, theme=theme),
            "02_recourse_evolution.png": plot_recourse_evolution(det_plan, det_net, book_res, ext_res, theme=theme),
            "03_seat_allocation.png": plot_seat_allocation(data, det_sales, book_res, ext_res, theme=theme),
            "04_plane_cost_sensitivity.png": plot_plane_cost_sensitivity(
                data, transfer_mode="williams_book", precomputed=sweep_results, theme=theme
            ),
        }
        for filename, fig in figures.items():
            path = out_dir / filename
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"Saved [{theme}]: {path}")


if __name__ == "__main__":
    main()