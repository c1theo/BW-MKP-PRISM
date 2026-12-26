# BW-MKP-PRISM v2: Pure C++20 Exact Simplex LP, Balas-Zemel |rc_j| Core, Cooperative Surrogate GA & Hyperplane TPTEA Across All 270 Official OR-Library MKP Benchmarks

**License:** CC-BY-4.0 | **Verification Status:** 100% Exact Integer `A x <= b` Verified (`540/540` Persisted Pure C++20 Certificates, `0` Violations, `0` Drift, Zero External Solvers)

## 1. Executive Summary

We present **BW-MKP-PRISM v2**, a 100% pure clean-room native C++20/OpenMP solver (zero external LP/MIP libraries, zero BKS inputs, strictly blind CLI) for the **Multi-Dimensional Knapsack Problem (MKP)**, evaluated across **ALL 270 official OR-Library Chu-Beasley benchmarks** (`mknapcb1.txt..mknapcb9.txt`: `m in {5, 10, 30}`, `n in {100, 250, 500}`, tightness `alpha in {0.25, 0.50, 0.75}`):

- **Exact Built-In C++20 Bounded-Variable Primal Simplex LP:** Converges to provable exact LP optimality on **`270/270`** instances in `< 1 ms`, matching Beasley's official `mkcbres.txt` LP upper bounds to max absolute error **`0.000050`**.
- **Controlled Equal-Time 4-Arm Ablation (`0.6 s`, 1 Thread, Pure C++20, `1,080` Verified Runs):**
  - Mean `% Gap to Exact LP UB`: **`BW-MKP-PRISM v1` `0.6895%`** vs `surrogate_greedy` `0.9291%` vs `tabu_nocore` `1.2668%` vs `greedy_utility` `1.5792%`.
  - Head-to-head (`270` instances): **`260W-8T-2L`** (`+267,243`, `p = 1.28e-44`) vs Greedy-Utility; **`266W-3T-1L`** (`+162,535`, `p = 1.56e-45`) vs Tabu No-Core; and **`220W-32T-18L`** (`+68,168`, `p = 3.91e-38`) vs Exact LP Surrogate-Greedy.
- **Flagship Pure C++20 `BW-MKP-PRISM v2` (`m in {5, 10}: 4.5 s, 4T`; `m = 30: 10.0 s, 8T`, Zero External Solvers, `270/270` Blind Run):**
  - Fusing exact unnormalized Balas-Zemel `|rc_j|` core ordering, zero-allocation tightest-slack-filtered Cooperative Steady-State Chu-Beasley Surrogate GA (Island 0 pure exact dual cone + Island 2 multi-cone perturbed duals), and Lai-Hao `TPTEA` Direct `(1,1)`-Swap Hyperplane-Locked Augmented-Penalty Tabu + `(1,2)/(2,1)` exact polish (`565,881,641` total generations across 270 instances, mean `2,095,858`/inst).
  - **Headline Score Across ALL 270 Official Instances:** Mean `% Gap to Exact LP UB` = **`0.5395%`** (median `0.2864%`, total profit **`32,441,884`**), vs Chu-Beasley (1997) `mkcbres.txt` **`0.5410%`** (`32,441,497`): **`62W-154T-54L`** (`+387` total profit, `216/270` matching or strictly exceeding CB97, `62/270` strictly beating CB97, Wilcoxon `p = 0.3720`).
  - **Massive Pure C++20 v2 Upgrade over v1:** **`197W-69T-4L`** (`+18,701` total profit, `p = 1.54e-34`), cutting mean LP gap from `0.6305%` down to **`0.5395%`** (`220W-49T-1L` vs deep Surrogate-Greedy, `p = 5.27e-38`).

## 2. Controlled Equal-Time 4-Arm Ablation (`0.6 s`, 1T, Pure C++20, `1,080` Verified Runs)

| Solver Arm | All 270 Gap to LP % | `m=5` Gap % | `m=10` Gap % | `m=30` Gap % | Total Profit | W-T-L vs PRISM v1 | Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy_utility` | 1.5792% | 0.7563% | 1.5540% | 2.4273% | 32,141,788 | 260W-8T-2L | 1.28e-44 |
| `tabu_nocore` | 1.2668% | 0.8105% | 1.2182% | 1.7718% | 32,246,496 | 266W-3T-1L | 1.56e-45 |
| `surrogate_greedy` | 0.9291% | 0.3696% | 0.7431% | 1.6747% | 32,340,863 | 220W-32T-18L | 3.91e-38 |
| **`bw_mkp_prism` (v1 Pure C++20)** | **0.6895%** | **0.3018%** | **0.5761%** | **1.1906%** | **32,409,031** | Reference | - |

## 3. Nine-Family Chu-Beasley Breakdown (`OR5x100` to `OR30x500`, `30` Instances Each)

| Family | `m x n` | Surrogate-Greedy (2.5s) | PRISM v1 Pure C++20 | Chu-Beasley 1997 GA | **PRISM v2 Pure C++20** | `v2 >= CB97` | `v2 > CB97` | `Delta Profit vs CB97` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OR5x100` | `5x100` | 0.5967% | 0.5900% | 0.5860% | **0.5860%** | 30/30 | 0/30 | +0 |
| `OR5x250` | `5x250` | 0.2015% | 0.1562% | 0.1409% | **0.1403%** | 25/30 | 6/30 | +30 |
| `OR5x500` | `5x500` | 0.1439% | 0.0690% | 0.0509% | **0.0521%** | 21/30 | 7/30 | -33 |
| `OR10x100` | `10x100` | 1.0759% | 1.0397% | 0.9463% | **0.9501%** | 28/30 | 0/30 | -48 |
| `OR10x250` | `10x250` | 0.5014% | 0.3660% | 0.3011% | **0.3014%** | 22/30 | 10/30 | +18 |
| `OR10x500` | `10x500` | 0.3534% | 0.1734% | 0.1351% | **0.1363%** | 16/30 | 9/30 | -30 |
| `OR30x100` | `30x100` | 2.0957% | 1.9332% | 1.6947% | **1.6849%** | 29/30 | 3/30 | +106 |
| `OR30x250` | `30x250` | 1.3012% | 0.8839% | 0.6672% | **0.6592%** | 24/30 | 11/30 | +169 |
| `OR30x500` | `30x500` | 0.8675% | 0.4627% | 0.3473% | **0.3449%** | 21/30 | 16/30 | +175 |
| **ALL 270** | **`9` Suites** | 0.7930% | 0.6305% | 0.5410% | **0.5395%** | **216/270** | **62/270** | **+387** |

## 4. Independent Zero-Tolerance Verification & Reproducibility

- Every single run (all `1,080` ablation runs, `540` v1 deep runs, and `270` v2 flagship runs = `1,890` pure C++20 runs) is verified by both the in-solver exact verifier and independent arbitrary-precision Python `verify_mkp.py` (`A x <= b` across all `m` constraints, `x in {0,1}^n`, `0` violations, `0` drift).
- All `270/270` v1 Pure C++20 certificates (`results/certs_pure/*.mkp.json`) and ALL `270/270` v2 Pure C++20 certificates (`results/certs_v2/*.mkp.json`) = **`540/540` pure C++20 certificates** are persisted on disk and independently verified by `pytest -v test_mkp_op16.py` alongside `6/6` hostile negative controls.
- Dashboard figure: `results/bw_mkp_prism_dashboard.png` (300 DPI).
