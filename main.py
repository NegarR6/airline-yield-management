"""Entry point to reproduce Williams (14.24) and compare model formulations."""

from __future__ import annotations

from src.yield_management.data import CLASSES, PERIODS, load_williams_data
from src.yield_management.simulation import (
    evaluate_deterministic_against_actual,
    run_rolling_horizon_stochastic,
)


def print_stochastic_report(title: str, mode: str) -> None:
    data = load_williams_data()
    res = run_rolling_horizon_stochastic(data, transfer_mode=mode)  # type: ignore[arg-type]

    print("=" * 72)
    print(f"{title}  (transfer_mode='{mode}')")
    print("=" * 72)
    for t in PERIODS:
        sol = res.stage_solutions[t]
        print(
            f"[Start of Period {t}] Expected Net Yield: £{sol.expected_net_yield:,.2f} "
            f"| Planes: {sol.planes_booked} | Prices: {sol.chosen_prices}"
        )

    print("\nRealized Operational Sales (Take-Off):")
    totals = {c: 0.0 for c in CLASSES}
    for t in PERIODS:
        sol = res.stage_solutions[t]
        row = ", ".join(
            f"{c}: {int(res.realized_sales[t][c])} @ £{int(sol.chosen_prices[c])}"
            for c in CLASSES
        )
        for c in CLASSES:
            totals[c] += res.realized_sales[t][c]
        print(f"  Period {t}: {row}  -> Gross £{res.realized_revenue_by_period[t]:,.0f}")

    print(
        f"\nTotal Seats Sold: { {c: int(v) for c, v in totals.items()} } "
        f"(Sum = {int(sum(totals.values()))} / {res.final_planes * 122})"
    )
    print(f"Final Net Yield (Integer Seats, Book Format): £{res.final_net_yield_integer_seats:,.2f}")
    print(f"Final Net Yield (Continuous LP Exact):        £{res.final_net_yield_continuous:,.2f}")


def main() -> None:
    data = load_williams_data()

    # 1. Exact reproduction of Williams (Section 14.24)
    print_stochastic_report("1. STOCHASTIC WITH RECOURSE — WILLIAMS BOOK MODEL", "williams_book")

    # 2. Rigorous Deterministic Expected-Demand Benchmark
    plan, det_sales, det_net = evaluate_deterministic_against_actual(
        data, transfer_mode="williams_book"
    )
    print("\n" + "=" * 72)
    print("2. DETERMINISTIC EXPECTED-DEMAND MODEL (NO RECOURSE)")
    print("=" * 72)
    print(f"Planned Expected Net Yield at Period 1: £{plan.expected_net_yield:,.2f}")
    for t in PERIODS:
        row = ", ".join(
            f"{c}: {int(det_sales[t][c])} (planned {plan.planned_sales[t][c]:.1f}) "
            f"@ £{int(plan.chosen_prices[t][c])}"
            for c in CLASSES
        )
        print(f"  Period {t}: {row}")
    print(f"Strict Realized Net Yield (Capped by Actual Demand): £{det_net:,.2f}")

    # 3. Model Audit: Improved Adjacent Per-Fleet Transfer Formulation
    print()
    print_stochastic_report(
        "3. MODEL EXTENSION — PER-FLEET ADJACENT TRANSFERS (0.1 * C_c * n)",
        "per_fleet_adjacent",
    )


if __name__ == "__main__":
    main()