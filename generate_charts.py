"""Generate and save all high-resolution presentation figures into outputs/figures/."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

from src.yield_management.data import load_williams_data
from src.yield_management.plotting import (
    plot_model_comparison,
    plot_plane_cost_sensitivity,
    plot_recourse_evolution,
    plot_seat_allocation,
)
from src.yield_management.simulation import (
    evaluate_deterministic_against_actual,
    run_rolling_horizon_stochastic,
)


def main() -> None:
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_williams_data()
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")
    ext_res = run_rolling_horizon_stochastic(data, transfer_mode="per_fleet_adjacent")
    det_plan, det_sales, det_net = evaluate_deterministic_against_actual(
        data, transfer_mode="williams_book"
    )

    figures = {
        "01_model_comparison.png": plot_model_comparison(det_net, book_res, ext_res),
        "02_recourse_evolution.png": plot_recourse_evolution(det_plan, det_net, book_res, ext_res),
        "03_seat_allocation.png": plot_seat_allocation(data, det_sales, book_res, ext_res),
        "04_plane_cost_sensitivity.png": plot_plane_cost_sensitivity(data, transfer_mode="williams_book"),
    }

    for filename, fig in figures.items():
        path = out_dir / filename
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()