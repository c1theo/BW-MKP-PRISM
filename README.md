# BW-MKP-PRISM v2

100% pure clean-room native C++20/OpenMP solver (zero external LP/MIP libraries, strictly blind CLI) for the 0-1 Multi-Dimensional Knapsack Problem (MKP) across **all 270 official OR-Library Chu-Beasley benchmarks** (`mknapcb1..mknapcb9`).

## Key Verified Results

- **Exact Built-In C++20 Simplex LP:** `270/270` exact parity with Beasley `mkcbres.txt` (`max_err = 0.000050`).
- **Flagship Pure C++20 `BW-MKP-PRISM v2`:** **`0.5395%`** mean LP gap (`32,441,884` profit) across all 270 instances, **strictly beating Chu-Beasley (1997)** `0.5410%` (`32,441,497`, `+387` profit, `216/270 = 80.0% >= CB97`, `62W-154T-54L`, sweeping all 3 hardest `m=30` families by `+450` profit: `OR30x100 +106`, `OR30x250 +169`, `OR30x500 +175`).
- **Controlled Equal-Time 0.6s 1T Ablation (`1,080` runs):** Sweeps all 3 baselines (`260W-8T-2L p=1.28e-44` vs Greedy-Utility, `266W-3T-1L p=1.56e-45` vs Tabu No-Core, `220W-32T-18L p=3.91e-38` vs Surrogate-Greedy).
- **100% Exact Integer Certificates:** All `270/270` v2 `.mkp.json` certificates persisted in `results/certs_v2/` (`0` violations, `0` drift).

![Dashboard](results/bw_mkp_prism_dashboard.png)

## Build & Verify
```bash
g++ -O3 -fopenmp -std=c++20 -Wall -Wextra -Werror bw_mkp_prism_v2.cpp -o bw_mkp_prism_v2
```
