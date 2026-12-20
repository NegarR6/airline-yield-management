<div align="center">

# ✈️ Airline Yield Management Optimization

**Multi-Stage Stochastic Mixed-Integer Linear Programming (MILP) with Rolling-Horizon Re-Optimization**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PuLP](https://img.shields.io/badge/Solver-PuLP%20%7C%20CBC-2E86C1?style=for-the-badge)](https://coin-or.github.io/pulp/)
[![Pytest](https://img.shields.io/badge/Tests-11%2F11%20Passing-1E8449?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_models.py)
[![Methodology](https://img.shields.io/badge/Method-Stochastic%20MILP-D35400?style=for-the-badge)](#mathematical-formulation)

*Dynamic seat pricing, provisional fleet sizing, and adjacent capacity reallocation under demand uncertainty.*  
*Benchmark implementation, numerical audit, and modeling extension of **H. Paul Williams (5th ed., Section 12.24)**.*

[Key Results](#executive-summary--key-results) •
[Architecture](#rolling-horizon-architecture) •
[Math Model](#mathematical-formulation) •
[Visual Analysis](#visual-analysis) •
[Quickstart](#quickstart)

</div>

---

## Project Overview

An airline seat is a classic **perishable inventory**: once the aircraft doors close, the value of an unsold seat drops to zero. Setting prices too low early burns scarce capacity, while pricing too high leaves seats empty under uncertain demand.

This repository provides a modular, reproducible Python implementation structured in **three clear research tiers**:
1. **Original Reference Model (Williams 12.24 / 13.24 / 14.24):** 3-stage stochastic MILP with provisional weekly fleet booking ($n \in \{0,\dots,6\}$ at `£50,000`/plane), discrete pricing ($3$ options per class per week), independent weekly demand scenarios ($3^3 = 27$ paths), and Williams's extreme-scenario sales-cap policy.
2. **Smaller Exact Equivalent Reformulation:** Eliminates 351 redundant auxiliary revenue variables ($r$) and 702 Big-M constraints with identical LP relaxation and optimal solutions.
3. **Proposed Extension, Audit & Sensitivity Analysis:** Per-fleet adjacent capacity transfers ($0.1 C_c n$), controlled ablation, formal VSS/EEV computation, fairer deterministic baselines, and exact analytical plane-cost breakpoints ($n = 0,\dots,6$).

---

## Executive Summary & Key Results

| Policy / Model Formulation | Week 1 Expected (£) | Realized Take-Off Yield (£) | Gain vs. Static Baseline | Seats Sold (F / B / E) | Load Factor |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1A. Static Deterministic** *(Mean Cap, No Re-Solve)* | £180,309 | **£174,760** | Baseline | 108 / 117 / 136 | 98.6% *(5 empty)* |
| **1B. Rolling Deterministic** *(Weekly Re-Solve)* | — | **£177,480** | +£2,720 (+1.6%) | 109 / 117 / 136 | 98.9% |
| **1C. Deterministic + W3 Topping-Up** *(Book p. 378)* | — | **£183,660** | +£8,900 (+5.1%) | 114 / 117 / 135 | **100.0%** |
| **2. Stochastic + Recourse** *(Williams Book 14.24)* | £169,544 | **£184,780** | **+£10,020 (+5.7%)\*** | 115 / 115 / 136 | **100.0%** |
| **3A. Ablation** *(Fleet-Scaled Only, No Adjacency)* | £175,508 | **£191,160** | +£16,400 (+9.4%) | 120 / 119 / 127 | **100.0%** |
| **3B. Stochastic + Recourse** *(Per-Fleet Adjacent Ext.)* | £176,259 | **£191,160** | **+£16,400 (+9.4%)** | 120 / 119 / 127 | **100.0%** |
| *Perfect Information Upper Bound (Hindsight)* | — | *£193,964* | — | *3 Planes* | *100.0%* |

*\*Realized operational gain of the Williams stochastic policy depends on the deterministic baseline rule: **+0.6%** (`+£1,120`) vs. topping-up, **+4.1%** (`+£7,300`) vs. rolling deterministic, and **+5.7%** (`+£10,020`) vs. static deterministic.*

### Scientific Findings & Audit Highlights
1. **Smaller Exact Equivalent MILP:** Eliminated **351 auxiliary revenue variables ($r$)** and **702 Big-M constraints** by writing revenue directly as $P_{tch} \cdot s$, cutting variables by **35.7%** (`982 → 631`) and constraints by **58.5%** (`1,200 → 498`) with the **exact same LP relaxation and optimal solution** (with analytically identical LP relaxation and pytest-verified identical MILP optimum).Both formulations achieve the exact same Period-1 LP relaxation (£172,928.67, n_LP = 3.3720, Integrality Gap = 2.00%), verified alongside Take-Off LP shadow prices via 11 automated pytest checks.
2. **Formal VSS vs. Realized Gain:** Classical Stage-1 $VSS = RP - EEV(n, p_1) = \mathbf{£0}$ because the expected-value model selects the same Stage-1 decisions ($n=3$, Week 1 prices `£1200/£900/£500`). Fixing *all three weeks'* prices to the deterministic plan gives $EEV_{\text{all-prices}} = £167,163.65$, isolating an expected **multi-week price-recourse value of `£2,380`**.
3. **Textbook Numerical Audit (Section 14.24):** Identified a 5-seat demand-cap violation in the printed deterministic table (`55` seats sold in Week 2 First Class vs. `50` actual demand in Table 12.19 = `£5,750`) and a `£300` summation error (`£180,210` printed vs. `£180,510` true sum), establishing the strict baseline at **`£174,760`**. Also quantified take-off transfer-cap rounding sensitivity: **`£183,760`** (strict floor caps `3/3/4`), **`£184,474`** (continuous unrounded `3.7/3.8/4.7`), and **`£184,780`** (book rounded `4/4/5`).
4. **Per-Fleet Adjacent Extension & Ablation:** Scaling the 10% transfer cap to fleet capacity ($0.1 C_c n$) with directed adjacent flows ($F \leftrightarrow B$, $B \leftrightarrow E$) raises realized net yield by **`+£6,380` (+3.5% over book)**. Controlled ablation (`fleet_scaled_only` also reaches `£191,160` at take-off) confirms fleet-scaling drives the realized gain while adjacency prevents non-physical $E \to F$ transfers.
5. **Exact Analytical Sensitivity ($n = 0,\dots,6$):** Computing $R^*_n$ for every integer fleet size proves $Z^*(c) = \max_n(R^*_n - c \cdot n)$ is convex piecewise-linear and **$n^* = 3$ planes remains optimal across `£38,648 – £83,017`** (`-22.7%` to `+66.0%` around `£50,000`).

---

## Rolling-Horizon Architecture

At the start of each week, the solver evaluates all remaining scenario paths under independent scenario probabilities ($P(i,j,k) = Q_i Q_j Q_k$), sets current-week prices, caps sales by $\min(\text{actual demand}, \max \text{scenario recommendation})$, fixes committed sales, and re-solves (locking fleet size $n$ at take-off to Period 3's final commitment):

```mermaid
flowchart LR
    A["Week 1 Start<br/>Solve 3-Stage MILP<br/>(27 Scenario Paths)"] --> B["Set W1 Prices<br/>Observe Realized Demand"]
    B --> C["Fix W1 Sales & Rev<br/>Solve 2-Stage MILP<br/>(9 Scenario Paths)"]
    C --> D["Set W2 Prices<br/>Observe Realized Demand"]
    D --> E["Fix W1-W2 Sales & Rev<br/>Solve 1-Stage MILP<br/>(3 Scenario Paths)"]
    E --> F["Lock Fleet n* at Take-Off<br/>Final Seat Allocation<br/>Net Yield: £184,780 / £191,160"]
```

---

## Mathematical Formulation

### Objective Function (Deterministic Equivalent MILP)
Under statistically independent weekly demand scenarios ($Q_1=0.1, Q_2=0.7, Q_3=0.2$):

$$\max \; Z = \sum_{i,c,h} Q_i P_{1ch} s_{1ich} + \sum_{i,j,c,h} Q_i Q_j P_{2ch} s_{2ijch} + \sum_{i,j,k,c,h} Q_i Q_j Q_k P_{3ch} s_{3ijkch} - 50000 \, n$$

### Core Linear Constraints
- **Single Price Option per Decision Node:** $\sum_{h=1}^{3} p_{1ch} = 1 \; (\forall c)$, $\sum_{h=1}^{3} p_{2ich} = 1 \; (\forall i,c)$, $\sum_{h=1}^{3} p_{3ijch} = 1 \; (\forall i,j,c)$
- **Demand-Bounded Sales:** $s_{1ich} \le D_{1ich} p_{1ch}$, $s_{2ijch} \le D_{2jch} p_{2ich}$, $s_{3ijkch} \le D_{3kch} p_{3ijch}$
- **Fleet Capacity Across All 27 Paths:** $\sum_h s_{1ich} + \sum_h s_{2ijch} + \sum_h s_{3ijkch} + u_{ijkc} - v_{ijkc} \le C_c n \quad (\forall i,j,k,c)$
- **Per-Fleet Directed Adjacent Transfers (Extension):**
  $$t_{FB} \le 0.1 C_F n, \quad t_{BF} + t_{BE} \le 0.1 C_B n, \quad t_{EB} \le 0.1 C_E n$$

<details>
<summary><b>Click to view exact Weekly Execution Trajectory & Complete Breakpoint Table (n = 0..6)</b></summary>

#### Weekly Benchmark Trajectory (Williams Model)
| Stage | Planes ($n^*$) | Optimal Prices (F / B / E) | Expected Net Yield | Realized Sales (F / B / E) | Realized Gross Rev |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Start of Week 1 | 3 | £1200 / £900 / £500 | £169,543.62 | 25 / 45 / 50 | £95,500 |
| Start of Week 2 | 3 | £1150 / £1100 / £700 | £172,968.66 | 50 / 45 / 50 | £142,000 |
| Start of Week 3 | 3 | £1500 / £800 / £480 | £176,392.40 | 40 / 25 / 36 | £97,280 |
| **Take-Off Total** | **3** | **100% Load Factor** | **Net: £184,780.00** | **115 / 115 / 136** | **£334,780** |

#### Exact Analytical Plane-Cost Breakpoints ($c^*_{n \to n-1} = R^*_n - R^*_{n-1}$)
| Fleet Size ($n^*$) | Expected Gross Revenue $R^*_n$ (£) | Marginal Revenue $R^*_n - R^*_{n-1}$ (£) | Optimal Cost Range $c$ (£) | Operational Regime |
| :---: | :---: | :---: | :---: | :--- |
| 6 | £365,100.0 | £264.5 | $£0 \le c \le £264$ | Maximum fleet capacity |
| 5 | £364,835.5 | £6,643.8 | $£264 \le c \le £6,644$ | Extreme low-cost expansion |
| 4 | £358,191.7 | £38,648.1 | $£6,644 \le c \le £38,648$ | Expansion justified |
| **3** | **£319,543.6** | **£83,016.7** | **`£38,648 ≤ c ≤ £83,017`** | **Current Cost (`£50k`) — Robust Zone** |
| 2 | £236,526.9 | £106,738.1 | $£83,017 \le c \le £106,738$ | Fleet downsizing |
| 1 | £129,788.8 | £129,788.8 | $£106,738 \le c \le £129,789$ | High-yield core demand only |
| 0 | £0.0 | — | $c \ge £129,789$ | Unprofitable (cancel flight) |

</details>

---

## Visual Analysis

*(Charts automatically adapt to GitHub Light & Dark themes)*

### 1. Operational Performance & Weekly Recourse Trajectory (*Flaw of Averages*)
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

### 2. Upward Seat Reallocation ($E \to B \to F$) & Exact Analytical Sensitivity ($n = 0 \dots 6$)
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
├── main.py                                     # CLI report: benchmarks, VSS, baselines, ablation & breakpoints
├── generate_charts.py                          # Exports 300-DPI light & dark figures
├── pyproject.toml                              # Pytest configuration & import paths
├── requirements.txt                            # Version-constrained dependencies (PuLP, pytest, matplotlib, pandas)
├── notebooks/
│   └── yield_management_presentation.ipynb     # Interactive English presentation & verification notebook
├── outputs/
│   ├── figures/                                # Light-theme figures (reports & notebooks)
│   └── figures_dark/                           # Dark-theme figures (Bento slide deck)
├── src/
│   └── yield_management/
│       ├── data.py                             # Immutable dataclass & Tables 12.17–12.19 validation
│       ├── models.py                           # Multi-stage MILP, Big-M verifier, ablation & exact breakpoints
│       ├── simulation.py                       # Rolling-horizon recourse, VSS/EEV & deterministic baselines
│       └── plotting.py                         # Dynamic dual-theme plotting & analytical sensitivity visualization
└── tests/
    └── test_models.py                          # 11 automated pytest benchmark, equivalence & validation tests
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
# Run full CLI report (Williams benchmark, VSS/EEV, baselines, ablation, breakpoints)
python main.py

# Regenerate all 300-DPI light & dark figures
python generate_charts.py

# Run all 11 automated tests
python -m pytest -v
```

### 3. Explore Interactive Presentation Notebook
Open `notebooks/yield_management_presentation.ipynb` in VS Code or Jupyter, select the `.venv` kernel, and run **Restart & Run All Cells**.

---

## References

1. **Williams, H. P.** (2013). *Model Building in Mathematical Programming* (5th ed.). John Wiley & Sons. (Sections 4.2, 12.24, 13.24 & 14.24).
2. **Talluri, K. T., & van Ryzin, G. J.** (2004). *The Theory and Practice of Revenue Management*. Springer.
3. **Birge, J. R., & Louveaux, F.** (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer.
4. **Laporte, G., & Louveaux, F. V.** (1993). "The Integer L-Shaped Method for Stochastic Integer Programs with Complete Recourse." *Operations Research Letters*, 13(3), 133–142.
5. **Belobaba, P. P.** (1989). "Application of a Probabilistic Decision Model to Airline Seat Inventory Control." *Operations Research*, 37(2), 183–197.
6. **McGill, J. I., & van Ryzin, G. J.** (1999). "Revenue Management: Research Overview and Prospects." *Transportation Science*, 33(2), 233–256.
7. **Chen, L., & Homem-de-Mello, T.** (2010). "Re-Solving Stochastic Programming Models for Airline Revenue Management." *Annals of Operations Research*, 177(1), 91–114.

---

<div align="center">
  <sub>Developed for the <b>Linear Optimization</b> Course • Built with Python, PuLP (CBC), Matplotlib & Pytest</sub>
</div>