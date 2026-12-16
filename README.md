<div align="center">

# ✈️ Airline Yield Management Optimization

**Multi-Stage Stochastic Mixed-Integer Linear Programming (MILP) with Rolling-Horizon Re-Optimization**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PuLP](https://img.shields.io/badge/Solver-PuLP%20%7C%20CBC-2E86C1?style=for-the-badge)](https://coin-or.github.io/pulp/)
[![Pytest](https://img.shields.io/badge/Tests-Passing-1E8449?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_models.py)
[![Methodology](https://img.shields.io/badge/Method-Stochastic%20MILP-D35400?style=for-the-badge)](#mathematical-formulation)

*Dynamic seat pricing, provisional fleet sizing, and adjacent capacity reallocation under demand uncertainty.*  
*Benchmark reproduction, numerical audit, and modeling extension of **H. Paul Williams (5th ed., Section 12.24)**.*

[Key Results](#executive-summary--key-results) •
[Architecture](#rolling-horizon-re-optimization-architecture) •
[Math Model](#mathematical-formulation) •
[Visual Analysis](#visual-analysis) •
[Quickstart](#quickstart)

</div>

---

## Project Overview

An airline seat is a classic **perishable inventory**: once the aircraft doors close, the value of an unsold seat drops to zero. Setting prices too low early burns scarce capacity, while pricing too high leaves seats empty under uncertain demand.

This repository provides a modular, fully tested Python implementation structured across **three explicit methodological tiers**:
1. **Original Benchmark Model (Williams, Section 12.24 / 13.24):** 3-week multi-stage stochastic MILP with provisional fleet booking ($n \in \{0,\dots,6\}$ at `£50,000`/plane, `122 seats`/plane), discrete weekly pricing (3 options per class), and weekly recourse.
2. **Computational Reformulation:** Exact linear simplification that removes 351 redundant revenue variables ($r$) and 702 Big-M constraints, plus fleet-locking and integer physical transfers at take-off.
3. **Proposed Extension (`Per-Fleet Adjacent Transfer`):** Scales the 10% seat reallocation cap to total fleet capacity ($0.1 C_c n$) with explicit directed adjacent flow constraints ($F \leftrightarrow B$, $B \leftrightarrow E$).

---

## Executive Summary & Key Results

| Model Formulation | Week 1 Expected (£) | Realized Take-Off Yield (£) | Realized Gain (Ex-Post) | Seats Sold (F / B / E) | Load Factor |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Deterministic** *(Expected Demand, No Recourse)* | £180,309 | **£174,760** | Baseline | 108 / 117 / 136 | 98.6% *(5 empty)* |
| **2. Stochastic + Recourse** *(Williams Book 14.24)* | £169,544 | **£184,780** | **+£10,020 (+5.7%)** | 115 / 115 / 136 | **100.0%** |
| **3. Stochastic + Recourse** *(Per-Fleet Adjacent Ext.)* | £176,259 | **£191,160** | **+£16,400 (+9.4%)** | 120 / 119 / 127 | **100.0%** |

### Key Scientific Contributions
1. **Tighter Equivalent MILP Formulation:** Eliminated **351 redundant revenue variables ($r$)** and **702 Big-M constraints** from Williams's printed formulation by exploiting fixed price parameters ($P_{tch} \cdot s$), cutting constraint count by **58.5%** (`1,200 → 498`) with identical optimal solutions in `< 1.8s`.
2. **Textbook Numerical Audit:** Identified a 5-seat demand-cap violation in Section 14.24's deterministic benchmark (`55` seats sold in Week 2 First Class vs. `50` actual demand in Table 12.19) plus a `£300` arithmetic discrepancy, establishing the strict baseline at `£174,760`. Also documented the exact `+£306` **rounding relaxation** (`£184,474 → £184,780`) caused by rounding the single-plane 10% transfer cap (`3.7 → 4`).
3. **Per-Fleet Adjacent Transfer Extension:** Scaling the 10% transfer cap to fleet capacity ($0.1 C_c n$) drives **+£6,380 (+3.5%)** additional realized profit (`100%` First Class demand coverage, `120 / 120`), while explicit directed adjacent flows ($F \leftrightarrow B$, $B \leftrightarrow E$) prevent non-physical direct $E \to F$ reallocations.
4. **Parametric Robustness Analysis:** Sweeping plane hire cost $c \in [£10\text{k}, £135\text{k}]$ shows that $Z^*(c) = \max_n(R^*_n - c \cdot n)$ is convex piecewise-linear with slope $-n^*$ and that **$n^* = 3$ planes remains optimal across `£38,648 – £83,017`** (withstands up to `+66%` cost increases).

---

## Rolling-Horizon Re-Optimization Architecture

At the start of each week, the solver evaluates all remaining future scenario paths simultaneously, executes the current week's pricing decision, observes out-of-sample realized demand (Table 12.19), fixes committed sales and revenue, and re-solves with recourse. Fleet size $n$ is booked **provisionally** during Weeks 1–3 (per Williams, Section 12.24) and **locked** to Period 3's final commitment at take-off:

```mermaid
flowchart LR
    A["Week 1 Start<br/>Solve 3-Stage MILP<br/>(27 Scenario Paths)"] --> B["Set W1 Prices<br/>Observe Realized Demand"]
    B --> C["Fix W1 Sales & Rev<br/>Solve 2-Stage MILP<br/>(9 Scenario Paths)"]
    C --> D["Set W2 Prices<br/>Observe Realized Demand"]
    D --> E["Fix W1-W2 Sales & Rev<br/>Solve 1-Stage MILP<br/>(3 Scenario Paths)"]
    E --> F["Lock Fleet (n*=3)<br/>Take-Off Allocation<br/>Net Yield: £184,780 / £191,160"]
```

---

## Mathematical Formulation

### Key Modeling Assumptions
- **Statistical Independence:** Weekly demand scenarios are assumed statistically independent ($P(i,j,k) = Q_i Q_j Q_k$), matching Williams's benchmark formulation.
- **Non-Anticipativity:** Pricing decisions in Week 2 ($p_{2ich}$) depend only on Week 1's realized scenario $i$, and Week 3 decisions ($p_{3ijch}$) depend only on $(i, j)$.
- **Provisional Fleet Booking:** Aircraft count $n$ may be adjusted during Weeks 1–3 as uncertainty resolves, then fixed at take-off with integer physical seat transfers.

### Objective Function (Deterministic Equivalent MILP)
Maximize expected net yield across all 27 scenario paths $(i, j, k) \in \{1,2,3\}^3$ with probabilities $Q_1=0.1, Q_2=0.7, Q_3=0.2$:

$$\max \; Z = \sum_{i,c,h} Q_i P_{1ch} s_{1ich} + \sum_{i,j,c,h} Q_i Q_j P_{2ch} s_{2ijch} + \sum_{i,j,k,c,h} Q_i Q_j Q_k P_{3ch} s_{3ijkch} - 50000 \, n$$

### Core Linear Constraints
- **Single Price Option per Node:** $\sum_{h=1}^{3} p_{1ch} = 1 \; (\forall c)$, $\sum_{h=1}^{3} p_{2ich} = 1 \; (\forall i,c)$, $\sum_{h=1}^{3} p_{3ijch} = 1 \; (\forall i,j,c)$
- **Demand-Bounded Sales:** $s_{1ich} \le D_{1ich} p_{1ch}$, $s_{2ijch} \le D_{2jch} p_{2ich}$, $s_{3ijkch} \le D_{3kch} p_{3ijch}$
- **Fleet Capacity Across All 27 Paths:** $\sum_h s_{1ich} + \sum_h s_{2ijch} + \sum_h s_{3ijkch} + u_{ijkc} - v_{ijkc} \le C_c n \quad (\forall i,j,k,c)$
- **Per-Fleet Directed Adjacent Transfers (Extension):**
  $$t_{FB} \le 0.1 C_F n, \quad t_{BF} + t_{BE} \le 0.1 C_B n, \quad t_{EB} \le 0.1 C_E n$$

<details>
<summary><b>Click to view exact Weekly Execution Trajectory & Sensitivity Breakpoints</b></summary>

#### Weekly Benchmark Trajectory (Williams Model)
| Stage | Planes ($n^*$) | Optimal Prices (F / B / E) | Expected Net Yield | Realized Sales (F / B / E) | Realized Gross Rev |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Start of Week 1 | 3 | £1200 / £900 / £500 | £169,543.62 | 25 / 45 / 50 | £95,500 |
| Start of Week 2 | 3 | £1150 / £1100 / £700 | £172,968.66 | 50 / 45 / 50 | £142,000 |
| Start of Week 3 | 3 | £1500 / £800 / £480 | £176,392.40 | 40 / 25 / 36 | £97,280 |
| **Take-Off Total** | **3** | **100% Load Factor** | **Net: £184,780.00** | **115 / 115 / 136** | **£334,780** |

#### Exact Analytical Plane-Cost Breakpoints ($c^*_{n \to n-1} = R^*_n - R^*_{n-1}$)
| Plane Hire Cost Range ($c$) | Optimal Fleet ($n^*$) | Marginal Expected Revenue | Operational Regime |
| :--- | :---: | :---: | :--- |
| $c \le £38,648$ | 4 planes | £38,648 | Expansion justified |
| **`£38,648 ≤ c ≤ £83,017`** | **3 planes** | **£83,017** | **Current Cost (`£50k`) — Robust Zone** |
| $£83,017 \le c \le £106,738$ | 2 planes | £106,738 | Fleet downsizing |
| $£106,738 \le c \le £129,789$ | 1 plane | £129,789 | High-yield core demand only |
| $c > £129,789$ | 0 planes | — | Unprofitable (cancel flight) |

</details>

---

## Visual Analysis

*(Charts automatically adapt to GitHub Light & Dark themes)*

### 1. Operational Performance & Deterministic Optimism Bias (*Flaw of Averages*)
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="outputs/figures_dark/01_model_comparison.png">
    <source media="(prefers-color-scheme: light)" srcset="outputs/figures/01_model_comparison.png">
    <img alt="Model Performance Comparison" src="outputs/figures/01_model_comparison.png" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="outputs/figures_dark/02_recourse_evolution.png">
    <source media="(prefers-color-scheme: light)" srcset="outputs/figures/02_recourse_evolution.png">
    <img alt="Weekly Recourse Trajectory" src="outputs/figures/02_recourse_evolution.png" width="49%">
  </picture>
</p>

### 2. Upward Seat Reallocation ($E \to B \to F$) & Parametric Sensitivity Analysis
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="outputs/figures_dark/03_seat_allocation.png">
    <source media="(prefers-color-scheme: light)" srcset="outputs/figures/03_seat_allocation.png">
    <img alt="Seat Allocation" src="outputs/figures/03_seat_allocation.png" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="outputs/figures_dark/04_plane_cost_sensitivity.png">
    <source media="(prefers-color-scheme: light)" srcset="outputs/figures/04_plane_cost_sensitivity.png">
    <img alt="Plane Cost Sensitivity" src="outputs/figures/04_plane_cost_sensitivity.png" width="49%">
  </picture>
</p>

---

## Repository Structure

```text
airline-yield-management/
├── main.py                                     # CLI entry point comparing all 3 models
├── generate_charts.py                          # Exports 300-DPI light & dark figures
├── pyproject.toml                              # Pytest configuration & import paths
├── requirements.txt                            # Pinned dependencies (PuLP 2.x, pytest, matplotlib, pandas)
├── notebooks/
│   └── yield_management_presentation.ipynb     # Interactive presentation & live verification notebook
├── outputs/
│   ├── figures/                                # Light-theme figures (reports & notebooks)
│   └── figures_dark/                           # Dark-theme figures (Bento slide deck)
├── src/
│   └── yield_management/
│       ├── data.py                             # Immutable dataclass & Tables 12.17–12.19 validation
│       ├── models.py                           # Multi-stage stochastic & deterministic MILP builders
│       ├── simulation.py                       # Rolling-horizon recourse engine
│       └── plotting.py                         # Dual-theme plotting & parametric cost sweep
└── tests/
    └── test_models.py                          # Automated pytest benchmark & validation suite
```

---

## Quickstart

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/NegarR6/airline-yield-management.git
cd airline-yield-management

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. Run Models, Charts, and Automated Tests
```bash
# Run full 3-model numerical comparison in CLI
python main.py

# Regenerate all 300-DPI light & dark figures
python generate_charts.py

# Run automated benchmark & validation tests
python -m pytest -v
```

### 3. Explore Interactive Presentation Notebook
Open `notebooks/yield_management_presentation.ipynb` in VS Code or Jupyter, select the `.venv` kernel, and run **Restart & Run All Cells**.

---

## References

1. **Williams, H. P.** (2013). *Model Building in Mathematical Programming* (5th ed.). John Wiley & Sons. (Sections 4.2, 12.24, 13.24 & 14.24).
2. **Talluri, K. T., & van Ryzin, G. J.** (2004). *The Theory and Practice of Revenue Management*. Springer.
3. **Birge, J. R., & Louveaux, F.** (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer.
4. **Belobaba, P. P.** (1989). "Application of a Probabilistic Decision Model to Airline Seat Inventory Control." *Operations Research*, 37(2), 183–197.
5. **McGill, J. I., & van Ryzin, G. J.** (1999). "Revenue Management: Research Overview and Prospects." *Transportation Science*, 33(2), 233–256.
6. **Chen, L., & Homem-de-Mello, T.** (2010). "Re-Solving Stochastic Programming Models for Airline Revenue Management." *Annals of Operations Research*, 177(1), 91–114.

---

<div align="center">
  <sub>Developed for the <b>Linear Optimization</b> Course • Built with Python, PuLP (CBC), Matplotlib & Pytest</sub>
</div>