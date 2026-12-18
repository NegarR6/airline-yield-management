"""Entry point to reproduce Williams (14.24), run baselines, VSS, ablation, and breakpoints."""

from __future__ import annotations

from src.yield_management.data import CLASSES, PERIODS, load_williams_data
from src.yield_management.models import TransferMode, compute_fleet_breakpoints
from src.yield_management.simulation import (
    compute_vss,
    evaluate_deterministic_against_actual,
    evaluate_deterministic_with_topup,
    evaluate_perfect_information,
    run_rolling_horizon_deterministic,
    run_rolling_horizon_stochastic,
)


def print_stochastic_report(title: str, mode: TransferMode) -> None:
    data = load_williams_data()
    seats_per_plane = sum(data.seat_capacity.values())
    res = run_rolling_horizon_stochastic(data, transfer_mode=mode)

    print("=" * 76)
    print(f"{title}  (transfer_mode='{mode}')")
    print("=" * 76)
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

    total_cap = res.final_planes * seats_per_plane
    print(
        f"\nTotal Seats Sold: { {c: int(v) for c, v in totals.items()} } "
        f"(Sum = {int(sum(totals.values()))} / {total_cap})"
    )
    print(f"Final Net Yield (Integer Seats, Book Rounded Caps): £{res.final_net_yield_integer_seats:,.2f}")
    print(f"Final Net Yield (Continuous Seats, Unrounded Caps): £{res.final_net_yield_continuous:,.2f}")
    print(f"Final Net Yield (Integer Seats, Strict Floor Caps): £{res.final_net_yield_floor_caps:,.2f}")


def main() -> None:
    data = load_williams_data()

    # 1. Exact reproduction of Williams (Section 14.24)
    print_stochastic_report("1. STOCHASTIC WITH RECOURSE — WILLIAMS BOOK MODEL", "williams_book")
    book_res = run_rolling_horizon_stochastic(data, transfer_mode="williams_book")

    # 2. Formal VSS & Value of Price Recourse
    vss = compute_vss(data, transfer_mode="williams_book")
    print("\n" + "=" * 76)
    print("2. FORMAL VALUE OF STOCHASTIC SOLUTION (VSS) & PRICE RECOURSE")
    print("=" * 76)
    print(f"RP  (Period 1 Stochastic Optimal):              £{vss.rp:,.2f}")
    print(f"EEV (Fix Stage-1 n & p1 from EV Model):         £{vss.eev_stage1:,.2f}  -> Standard VSS = £{vss.vss_stage1:,.2f}")
    print(f"EEV (Fix All 3 Weeks' Prices from EV Model):    £{vss.eev_all_prices:,.2f}  -> Price Recourse Value = £{vss.price_recourse_value:,.2f}")

    # 3. Deterministic Baselines & Hindsight Upper Bound
    plan, det_sales, det_static = evaluate_deterministic_against_actual(data, transfer_mode="williams_book")
    det_rolling, _, _ = run_rolling_horizon_deterministic(data, transfer_mode="williams_book")
    det_topup, _, _ = evaluate_deterministic_with_topup(data, transfer_mode="williams_book")
    pi_yield, pi_planes, _ = evaluate_perfect_information(data, transfer_mode="williams_book")

    print("\n" + "=" * 76)
    print("3. DETERMINISTIC BASELINES VS. STOCHASTIC BOOK (£184,780) & PERFECT INFO")
    print("=" * 76)
    print(f"Planned Expected Net Yield at Period 1:         £{plan.expected_net_yield:,.2f}")
    for name, val in [
        ("Static Deterministic (Mean Cap, No Recourse)", det_static),
        ("Rolling Deterministic (Weekly Re-Solve)", det_rolling),
        ("Deterministic + Week 3 Topping-Up (Book p.378)", det_topup),
    ]:
        diff = book_res.final_net_yield_integer_seats - val
        pct = (diff / val) * 100.0
        print(f"  {name:<47} £{val:>10,.2f}  | Stochastic Gain: +£{diff:>8,.2f} (+{pct:.1f}%)")
    print(f"  {'Perfect Information Upper Bound (Hindsight)':<47} £{pi_yield:>10,.2f}  ({pi_planes} planes)")

    # 4. Ablation & Per-Fleet Adjacent Extension
    print()
    print_stochastic_report(
        "4A. ABLATION — FLEET-SCALED TRANSFERS WITHOUT ADJACENCY",
        "fleet_scaled_only",
    )
    print()
    print_stochastic_report(
        "4B. MODEL EXTENSION — PER-FLEET ADJACENT TRANSFERS (0.1 * C_c * n)",
        "per_fleet_adjacent",
    )

    # 5. Exact Analytical Plane-Cost Breakpoints (n = 0..6)
    print("\n" + "=" * 76)
    print("5. EXACT ANALYTICAL FLEET-SIZE BREAKPOINTS (williams_book)")
    print("=" * 76)
    print(f"{'n':>3} | {'R*_n (£)':>12} | {'Marginal R_n-R_{n-1}':>20} | {'Optimal Cost Range c (£)'}")
    print("-" * 76)
    for row in compute_fleet_breakpoints(data, transfer_mode="williams_book"):
        marg_str = "—" if row.marginal_revenue is None else f"£{row.marginal_revenue:,.1f}"
        range_str = (
            f"c >= £{row.cost_min:,.0f}"
            if row.cost_max is None
            else f"£{row.cost_min:,.0f} <= c <= £{row.cost_max:,.0f}"
        )
        print(f"{row.planes:>3} | £{row.expected_gross_revenue:>11,.1f} | {marg_str:>20} | {range_str}")


if __name__ == "__main__":
    main()