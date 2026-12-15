"""Data definitions and validation for the Airline Yield Management problem.

Source: H. Paul Williams, Model Building in Mathematical Programming (5th ed.),
Section 12.24 (Tables 12.17, 12.18, 12.19).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

CLASSES: Tuple[str, ...] = ("First", "Business", "Economy")
OPTIONS: Tuple[int, ...] = (1, 2, 3)
SCENARIOS: Tuple[int, ...] = (1, 2, 3)
PERIODS: Tuple[int, ...] = (1, 2, 3)


@dataclass(frozen=True)
class YieldProblemData:
    """Immutable container for all problem parameters."""

    max_planes: int
    plane_cost: float
    seat_capacity: Dict[str, int]
    transfer_limit_ratio: float
    scenario_probs: Dict[int, float]
    # prices[period][seat_class][option] -> price (£)
    prices: Dict[int, Dict[str, Dict[int, float]]]
    # forecast_demand[period][scenario][seat_class][option] -> demand (seats)
    forecast_demand: Dict[int, Dict[int, Dict[str, Dict[int, int]]]]
    # actual_demand[period][seat_class][option] -> realized demand (Table 12.19)
    actual_demand: Dict[int, Dict[str, Dict[int, int]]]

    def __post_init__(self) -> None:
        prob_sum = sum(self.scenario_probs.values())
        if abs(prob_sum - 1.0) > 1e-9:
            raise ValueError(f"Scenario probabilities must sum to 1.0, got {prob_sum}")

    def expected_demand(self, period: int, seat_class: str, option: int) -> float:
        """Compute expected demand E[D] across scenarios for deterministic comparison."""
        return sum(
            self.scenario_probs[s] * self.forecast_demand[period][s][seat_class][option]
            for s in SCENARIOS
        )


def load_williams_data() -> YieldProblemData:
    """Return the exact dataset from Williams (5th ed.), Section 12.24."""
    return YieldProblemData(
        max_planes=6,
        plane_cost=50_000.0,
        seat_capacity={"First": 37, "Business": 38, "Economy": 47},
        transfer_limit_ratio=0.10,
        scenario_probs={1: 0.1, 2: 0.7, 3: 0.2},
        # Table 12.17
        prices={
            1: {
                "First": {1: 1200, 2: 1000, 3: 950},
                "Business": {1: 900, 2: 800, 3: 600},
                "Economy": {1: 500, 2: 300, 3: 200},
            },
            2: {
                "First": {1: 1400, 2: 1300, 3: 1150},
                "Business": {1: 1100, 2: 900, 3: 750},
                "Economy": {1: 700, 2: 400, 3: 350},
            },
            3: {
                "First": {1: 1500, 2: 900, 3: 850},
                "Business": {1: 820, 2: 800, 3: 500},
                "Economy": {1: 480, 2: 470, 3: 450},
            },
        },
        # Table 12.18
        forecast_demand={
            1: {
                1: {
                    "First": {1: 10, 2: 15, 3: 20},
                    "Business": {1: 20, 2: 25, 3: 35},
                    "Economy": {1: 45, 2: 55, 3: 60},
                },
                2: {
                    "First": {1: 20, 2: 25, 3: 35},
                    "Business": {1: 40, 2: 42, 3: 45},
                    "Economy": {1: 50, 2: 52, 3: 63},
                },
                3: {
                    "First": {1: 45, 2: 50, 3: 60},
                    "Business": {1: 45, 2: 46, 3: 47},
                    "Economy": {1: 55, 2: 56, 3: 64},
                },
            },
            2: {
                1: {
                    "First": {1: 20, 2: 25, 3: 35},
                    "Business": {1: 42, 2: 45, 3: 46},
                    "Economy": {1: 50, 2: 52, 3: 60},
                },
                2: {
                    "First": {1: 10, 2: 40, 3: 50},
                    "Business": {1: 50, 2: 60, 3: 80},
                    "Economy": {1: 60, 2: 65, 3: 90},
                },
                3: {
                    "First": {1: 50, 2: 55, 3: 80},
                    "Business": {1: 20, 2: 30, 3: 50},
                    "Economy": {1: 10, 2: 40, 3: 60},
                },
            },
            3: {
                1: {
                    "First": {1: 30, 2: 35, 3: 40},
                    "Business": {1: 40, 2: 50, 3: 55},
                    "Economy": {1: 50, 2: 60, 3: 80},
                },
                2: {
                    "First": {1: 30, 2: 40, 3: 60},
                    "Business": {1: 10, 2: 40, 3: 45},
                    "Economy": {1: 50, 2: 60, 3: 70},
                },
                3: {
                    "First": {1: 50, 2: 70, 3: 80},
                    "Business": {1: 40, 2: 45, 3: 60},
                    "Economy": {1: 60, 2: 65, 3: 70},
                },
            },
        },
        # Table 12.19 (realized hindsight demand)
        actual_demand={
            1: {
                "First": {1: 25, 2: 30, 3: 40},
                "Business": {1: 50, 2: 40, 3: 45},
                "Economy": {1: 50, 2: 53, 3: 65},
            },
            2: {
                "First": {1: 22, 2: 45, 3: 50},
                "Business": {1: 45, 2: 55, 3: 75},
                "Economy": {1: 50, 2: 60, 3: 80},
            },
            3: {
                "First": {1: 45, 2: 60, 3: 75},
                "Business": {1: 20, 2: 40, 3: 50},
                "Economy": {1: 55, 2: 60, 3: 75},
            },
        },
    )