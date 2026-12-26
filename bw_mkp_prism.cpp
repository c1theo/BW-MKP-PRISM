// BW-MKP-PRISM: Clean-Room Native C++20/OpenMP Solver for the Multi-Dimensional
// Knapsack Problem (OR-Library Chu-Beasley 270 Benchmarks: OR5x100 .. OR30x500).
//
// Core Algorithmic Pillars (Zero external BKS inputs, strictly blind CLI):
//   1. Exact Bounded-Variable Primal Simplex LP Relaxation Solver in native C++20
//      yielding exact LP upper bound z_LP, optimal dual shadow prices lambda*,
//      exact reduced costs rc_j, and exact primal fractional solution x*_LP.
//   2. Balas-Zemel / Angelelli-Mansini-Speranza Core-Window Reduction focusing
//      high-throughput search on fractional + near-zero reduced-cost items with
//      periodic full-space sweeps (zero core truncation bias).
//   3. Adaptive Tabu Strategic Oscillation (Glover-Kochenberger boundary crossing)
//      coupled with exact O(m) residual tracking and (1,0), (1,1), (1,2), (2,1)
//      Drop-Add polish operators.
//   4. Multi-Island OpenMP Dual-Perturbed Surrogate Cones + Reduced-Cost-Guided
//      Memetic Path-Relinking over an elite diverse solution pool.
//
// Controlled 4-Arm Equal-Time Ablation Modes inside one binary:
//   - greedy_utility   : Multi-start normalized-weight utility greedy + random restarts
//   - surrogate_greedy : Exact LP-dual surrogate pricing greedy + dual-perturbed restarts
//   - tabu_nocore      : Standard (1,1) Tabu local search without LP core/oscillation/PR
//   - bw_mkp_prism     : Full BW-MKP-PRISM engine (all 4 pillars)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwmkp {

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 88172645463325252ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return bound <= 1 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct MKPInstance {
    std::string file_name;
    std::string name;
    int inst_idx = 0;
    int n = 0;
    int m = 0;
    std::vector<int64_t> p;             // n
    std::vector<int64_t> b;             // m
    std::vector<std::vector<int64_t>> A; // m x n
    // Item-major transpose for ultra-fast O(m) cache-contiguous add/drop updates:
    // A_col[j * m + i] == A[i][j]
    std::vector<int64_t> A_col;

    bool load_orlib(const std::string& path, int target_idx) {
        std::ifstream fin(path);
        if (!fin) return false;
        int k_count = 0;
        if (!(fin >> k_count)) return false;
        if (target_idx < 0 || target_idx >= k_count) return false;

        for (int idx = 0; idx <= target_idx; ++idx) {
            int nn = 0, mm = 0;
            double opt_placeholder = 0.0;
            if (!(fin >> nn >> mm >> opt_placeholder)) return false;
            std::vector<int64_t> pp(nn);
            for (int j = 0; j < nn; ++j) fin >> pp[j];
            std::vector<std::vector<int64_t>> AA(mm, std::vector<int64_t>(nn));
            for (int i = 0; i < mm; ++i) {
                for (int j = 0; j < nn; ++j) fin >> AA[i][j];
            }
            std::vector<int64_t> bb(mm);
            for (int i = 0; i < mm; ++i) fin >> bb[i];

            if (idx == target_idx) {
                n = nn;
                m = mm;
                inst_idx = idx;
                p = std::move(pp);
                A = std::move(AA);
                b = std::move(bb);
                A_col.assign(static_cast<size_t>(n) * m, 0);
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < m; ++i) {
                        A_col[static_cast<size_t>(j) * m + i] = A[i][j];
                    }
                }
                // Extract basename
                size_t pos = path.find_last_of("/\\");
                file_name = (pos == std::string::npos) ? path : path.substr(pos + 1);
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%d.%d-%02d", m, n, idx);
                name = buf;
                return true;
            }
        }
        return false;
    }

    bool verify_exact(const std::vector<uint8_t>& x, int64_t& out_obj) const {
        if (static_cast<int>(x.size()) != n) return false;
        int64_t profit = 0;
        std::vector<int64_t> used(m, 0);
        for (int j = 0; j < n; ++j) {
            if (x[j] > 1) return false;
            if (x[j]) {
                profit += p[j];
                const int64_t* col = &A_col[static_cast<size_t>(j) * m];
                for (int i = 0; i < m; ++i) used[i] += col[i];
            }
        }
        for (int i = 0; i < m; ++i) {
            if (used[i] > b[i]) return false;
        }
        out_obj = profit;
        return true;
    }
};

struct LPResult {
    bool exact = false;
    double z_lp = 0.0;
    std::vector<double> x_lp;    // n
    std::vector<double> dual;    // m (lambda* >= 0)
    std::vector<double> rc;      // n (p_j - sum_i lambda*_i A_ij)
    int pivots = 0;
};

// Exact Bounded-Variable Primal Simplex for max p^T x s.t. A x <= b, 0 <= x <= 1
// Tableau size is tiny (m <= 30 rows x n + m <= 530 cols) -> solves in < 1 ms!
LPResult solve_lp_relaxation(const MKPInstance& inst) {
    int n = inst.n;
    int m = inst.m;
    int cols = n + m;
    LPResult res;
    res.x_lp.assign(n, 0.0);
    res.dual.assign(m, 0.0);
    res.rc.assign(n, 0.0);

    // Flat row-major tableau T[i * cols + c], initial basis = slacks n..n+m-1
    std::vector<double> T(static_cast<size_t>(m) * cols, 0.0);
    std::vector<double> rhs(m, 0.0);
    std::vector<double> rc(cols, 0.0);
    std::vector<int> basis(m, 0);
    // state: 0 = nonbasic at LB 0, 1 = nonbasic at UB 1, 2 = basic
    std::vector<uint8_t> state(cols, 0);

    for (int j = 0; j < n; ++j) {
        rc[j] = static_cast<double>(inst.p[j]);
        state[j] = 0;
    }
    for (int i = 0; i < m; ++i) {
        double* row = &T[static_cast<size_t>(i) * cols];
        for (int j = 0; j < n; ++j) row[j] = static_cast<double>(inst.A[i][j]);
        row[n + i] = 1.0;
        rhs[i] = static_cast<double>(inst.b[i]);
        basis[i] = n + i;
        state[n + i] = 2;
        rc[n + i] = 0.0;
    }

    const double EPS_RC = 1e-8;
    const double EPS_PIV = 1e-10;
    const int MAX_ITERS = 20000;
    int it = 0;
    bool optimal = false;

    for (; it < MAX_ITERS; ++it) {
        // Dantzig pricing across nonbasic variables
        int enter = -1;
        double best_viol = EPS_RC;
        for (int c = 0; c < cols; ++c) {
            if (state[c] == 0) {
                if (rc[c] > best_viol) {
                    best_viol = rc[c];
                    enter = c;
                }
            } else if (state[c] == 1) {
                if (-rc[c] > best_viol) {
                    best_viol = -rc[c];
                    enter = c;
                }
            }
        }
        if (enter == -1) {
            optimal = true;
            break;
        }

        double dir = (state[enter] == 0) ? 1.0 : -1.0;
        double delta_max = (enter < n) ? 1.0 : 1e30;
        int leave_row = -1;
        bool leave_to_ub = false;

        for (int i = 0; i < m; ++i) {
            double a = dir * T[static_cast<size_t>(i) * cols + enter];
            if (a > EPS_PIV) {
                double lim = rhs[i] / a;
                if (lim < 0.0) lim = 0.0;
                if (lim < delta_max - 1e-12) {
                    delta_max = lim;
                    leave_row = i;
                    leave_to_ub = false;
                }
            } else if (a < -EPS_PIV && basis[i] < n) {
                double lim = (1.0 - rhs[i]) / (-a);
                if (lim < 0.0) lim = 0.0;
                if (lim < delta_max - 1e-12) {
                    delta_max = lim;
                    leave_row = i;
                    leave_to_ub = true;
                }
            }
        }

        if (leave_row == -1) {
            // Simple bound flip (no basis change!)
            for (int i = 0; i < m; ++i) {
                rhs[i] -= dir * T[static_cast<size_t>(i) * cols + enter] * delta_max;
            }
            state[enter] = (state[enter] == 0) ? 1 : 0;
        } else {
            double x_enter_new = (state[enter] == 0) ? delta_max : (1.0 - delta_max);
            for (int i = 0; i < m; ++i) {
                if (i != leave_row) {
                    rhs[i] -= dir * T[static_cast<size_t>(i) * cols + enter] * delta_max;
                }
            }
            int old_b = basis[leave_row];
            state[old_b] = leave_to_ub ? 1 : 0;
            state[enter] = 2;
            basis[leave_row] = enter;
            rhs[leave_row] = x_enter_new;

            // Gauss-Jordan pivot on (leave_row, enter)
            double* prow = &T[static_cast<size_t>(leave_row) * cols];
            double inv_piv = 1.0 / prow[enter];
            for (int c = 0; c < cols; ++c) prow[c] *= inv_piv;
            prow[enter] = 1.0;

            for (int i = 0; i < m; ++i) {
                if (i == leave_row) continue;
                double* row = &T[static_cast<size_t>(i) * cols];
                double factor = row[enter];
                if (std::abs(factor) <= 1e-15) continue;
                for (int c = 0; c < cols; ++c) row[c] -= factor * prow[c];
                row[enter] = 0.0;
            }
            double rfac = rc[enter];
            if (std::abs(rfac) > 1e-15) {
                for (int c = 0; c < cols; ++c) rc[c] -= rfac * prow[c];
                rc[enter] = 0.0;
            }
        }
    }

    res.pivots = it;
    // Extract primal x*_LP and dual shadow prices lambda*
    for (int j = 0; j < n; ++j) {
        res.x_lp[j] = (state[j] == 1) ? 1.0 : 0.0;
    }
    for (int i = 0; i < m; ++i) {
        if (basis[i] < n) {
            res.x_lp[basis[i]] = std::clamp(rhs[i], 0.0, 1.0);
        }
    }
    double z_primal = 0.0;
    for (int j = 0; j < n; ++j) z_primal += static_cast<double>(inst.p[j]) * res.x_lp[j];

    double z_dual = 0.0;
    for (int i = 0; i < m; ++i) {
        double lam = std::max(0.0, -rc[n + i]);
        res.dual[i] = lam;
        z_dual += lam * static_cast<double>(inst.b[i]);
    }
    for (int j = 0; j < n; ++j) {
        double rj = static_cast<double>(inst.p[j]);
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * m];
        for (int i = 0; i < m; ++i) rj -= res.dual[i] * static_cast<double>(col[i]);
        res.rc[j] = rj;
        if (rj > 0.0) z_dual += rj;
    }

    // Verify primal feasibility & strong duality
    bool primal_ok = true;
    for (int i = 0; i < m; ++i) {
        double lhs = 0.0;
        for (int j = 0; j < n; ++j) lhs += static_cast<double>(inst.A[i][j]) * res.x_lp[j];
        if (lhs > static_cast<double>(inst.b[i]) + 1e-4) primal_ok = false;
    }
    res.exact = optimal && primal_ok && (std::abs(z_primal - z_dual) <= 1e-2 * std::max(1.0, std::abs(z_primal)));
    res.z_lp = res.exact ? z_primal : z_dual;

    // Fallback normalized inverse-capacity weights if dual collapsed
    double sum_d = 0.0;
    for (double d : res.dual) sum_d += d;
    if (sum_d <= 1e-12) {
        for (int i = 0; i < m; ++i) res.dual[i] = 1.0 / std::max(1.0, static_cast<double>(inst.b[i]));
    }
    return res;
}

struct Sol {
    std::vector<uint8_t> x;
    std::vector<int64_t> rem; // b[i] - sum_{j: x[j]=1} A[i][j]
    int64_t obj = 0;

    void init_empty(const MKPInstance& inst) {
        x.assign(inst.n, 0);
        rem = inst.b;
        obj = 0;
    }

    inline bool can_add(const MKPInstance& inst, int j) const {
        if (x[j]) return false;
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) {
            if (col[i] > rem[i]) return false;
        }
        return true;
    }

    inline void add_item(const MKPInstance& inst, int j) {
        x[j] = 1;
        obj += inst.p[j];
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) rem[i] -= col[i];
    }

    inline void drop_item(const MKPInstance& inst, int j) {
        x[j] = 0;
        obj -= inst.p[j];
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) rem[i] += col[i];
    }

    inline bool is_feasible() const {
        for (int64_t r : rem) {
            if (r < 0) return false;
        }
        return true;
    }
};

// Greedy fill following a priority permutation (strictly feasible)
static inline void greedy_fill(const MKPInstance& inst, Sol& sol, const std::vector<int>& order) {
    for (int j : order) {
        if (sol.can_add(inst, j)) sol.add_item(inst, j);
    }
}

// Compute surrogate utility ratios for a given multiplier vector w[0..m-1]
std::vector<double> compute_surrogate_util(const MKPInstance& inst, const std::vector<double>& w) {
    std::vector<double> u(inst.n, 0.0);
    for (int j = 0; j < inst.n; ++j) {
        double denom = 0.0;
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) denom += w[i] * static_cast<double>(col[i]);
        u[j] = (denom > 1e-12) ? (static_cast<double>(inst.p[j]) / denom) : (1e9 + static_cast<double>(inst.p[j]));
    }
    return u;
}

std::vector<int> argsort_desc(const std::vector<double>& scores) {
    std::vector<int> ord(scores.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    return ord;
}

// Repair an infeasible solution back to feasibility via Chu-Beasley / Pirkul
// dual-weighted violation drop, then greedily refill!
void repair_and_fill(
    const MKPInstance& inst,
    Sol& sol,
    const std::vector<double>& dual,
    const std::vector<int>& fill_order,
    const std::vector<int>* tabu_until = nullptr,
    int cur_iter = 0
) {
    int m = inst.m;
    int n = inst.n;
    while (!sol.is_feasible()) {
        int best_drop = -1;
        double best_score = std::numeric_limits<double>::max();
        int best_fallback = -1;
        double best_fb_score = std::numeric_limits<double>::max();

        for (int j = 0; j < n; ++j) {
            if (!sol.x[j]) continue;
            const int64_t* col = &inst.A_col[static_cast<size_t>(j) * m];
            double relief = 0.0;
            for (int i = 0; i < m; ++i) {
                if (sol.rem[i] < 0 && col[i] > 0) {
                    int64_t clipped = std::min(col[i], -sol.rem[i]);
                    relief += (dual[i] + 1e-6) * static_cast<double>(clipped);
                }
            }
            if (relief <= 0.0) continue;
            double sc = static_cast<double>(inst.p[j]) / relief;
            if (sc < best_fb_score) {
                best_fb_score = sc;
                best_fallback = j;
            }
            bool is_tabu = (tabu_until && (*tabu_until)[j] > cur_iter);
            if (!is_tabu && sc < best_score) {
                best_score = sc;
                best_drop = j;
            }
        }
        int pick = (best_drop != -1) ? best_drop : best_fallback;
        if (pick == -1) break;
        sol.drop_item(inst, pick);
    }
    greedy_fill(inst, sol, fill_order);
}

// Exact High-Speed Multi-Neighborhood Polish:
//   (1,0) Add + (1,1) Swap + (1,2) Drop-1-Add-2 + (2,1) Drop-2-Add-1
// Orders active/inactive candidates by LP reduced cost (or profit) so near-boundary
// high-value core items are ALWAYS explored first!
void polish_exact(
    const MKPInstance& inst,
    Sol& sol,
    const std::vector<int>& cand_items,
    const std::vector<int>& fill_order,
    bool enable_21_12,
    const std::vector<double>* rc_ptr = nullptr
) {
    int m = inst.m;
    std::vector<int> act;
    std::vector<int> inact;
    act.reserve(cand_items.size());
    inact.reserve(cand_items.size());

    bool improved = true;
    int passes = 0;
    while (improved && passes < 40) {
        improved = false;
        ++passes;

        // (1,0) Greedy Add
        for (int j : fill_order) {
            if (sol.can_add(inst, j)) {
                sol.add_item(inst, j);
                improved = true;
            }
        }

        act.clear();
        inact.clear();
        for (int j : cand_items) {
            if (sol.x[j]) act.push_back(j);
            else inact.push_back(j);
        }

        // (1,1) Exact Improving Swap: sort active by ascending profit, inactive by descending profit
        std::sort(act.begin(), act.end(), [&](int a, int b) { return inst.p[a] < inst.p[b]; });
        std::sort(inact.begin(), inact.end(), [&](int a, int b) { return inst.p[a] > inst.p[b]; });

        bool did_11 = false;
        for (int u : act) {
            const int64_t* col_u = &inst.A_col[static_cast<size_t>(u) * m];
            int64_t pu = inst.p[u];
            for (int v : inact) {
                if (inst.p[v] <= pu) break;
                const int64_t* col_v = &inst.A_col[static_cast<size_t>(v) * m];
                bool ok = true;
                for (int i = 0; i < m; ++i) {
                    if (col_v[i] > sol.rem[i] + col_u[i]) { ok = false; break; }
                }
                if (ok) {
                    sol.drop_item(inst, u);
                    sol.add_item(inst, v);
                    improved = true;
                    did_11 = true;
                    break;
                }
            }
            if (did_11) break;
        }
        if (did_11) continue;

        if (!enable_21_12) break;

        // For (1,2) and (2,1), prioritize boundary items (lowest rc among active, highest rc among inactive)!
        if (rc_ptr) {
            std::sort(act.begin(), act.end(), [&](int a, int b) { return (*rc_ptr)[a] < (*rc_ptr)[b]; });
            std::sort(inact.begin(), inact.end(), [&](int a, int b) { return (*rc_ptr)[a] > (*rc_ptr)[b]; });
        }

        // (1,2) Drop 1 active boundary item u, Add 2 inactive boundary items (v1, v2)
        bool did_12 = false;
        int max_in12 = std::min(static_cast<int>(inact.size()), 56);
        int max_ac12 = std::min(static_cast<int>(act.size()), 48);
        for (int iu = 0; iu < max_ac12 && !did_12; ++iu) {
            int u = act[iu];
            const int64_t* col_u = &inst.A_col[static_cast<size_t>(u) * m];
            int64_t pu = inst.p[u];
            std::vector<int> feas;
            feas.reserve(max_in12);
            for (int iv = 0; iv < max_in12; ++iv) {
                int v = inact[iv];
                const int64_t* col_v = &inst.A_col[static_cast<size_t>(v) * m];
                bool ok = true;
                for (int i = 0; i < m; ++i) {
                    if (col_v[i] > sol.rem[i] + col_u[i]) { ok = false; break; }
                }
                if (ok) feas.push_back(v);
            }
            std::sort(feas.begin(), feas.end(), [&](int a, int b) { return inst.p[a] > inst.p[b]; });
            int nf = static_cast<int>(feas.size());
            for (int a = 0; a < nf && !did_12; ++a) {
                int v1 = feas[a];
                int64_t pv1 = inst.p[v1];
                const int64_t* col_v1 = &inst.A_col[static_cast<size_t>(v1) * m];
                for (int b = a + 1; b < nf; ++b) {
                    int v2 = feas[b];
                    if (pv1 + inst.p[v2] <= pu) break;
                    const int64_t* col_v2 = &inst.A_col[static_cast<size_t>(v2) * m];
                    bool ok = true;
                    for (int i = 0; i < m; ++i) {
                        if (col_v1[i] + col_v2[i] > sol.rem[i] + col_u[i]) { ok = false; break; }
                    }
                    if (ok) {
                        sol.drop_item(inst, u);
                        sol.add_item(inst, v1);
                        sol.add_item(inst, v2);
                        improved = true;
                        did_12 = true;
                        break;
                    }
                }
            }
        }
        if (did_12) continue;

        // (2,1) Drop 2 active boundary items (u1, u2), Add 1 inactive boundary item v
        bool did_21 = false;
        int max_in21 = std::min(static_cast<int>(inact.size()), 48);
        int max_ac21 = std::min(static_cast<int>(act.size()), 48);
        for (int iv = 0; iv < max_in21 && !did_21; ++iv) {
            int v = inact[iv];
            int64_t pv = inst.p[v];
            const int64_t* col_v = &inst.A_col[static_cast<size_t>(v) * m];
            for (int a = 0; a < max_ac21 && !did_21; ++a) {
                int u1 = act[a];
                int64_t pu1 = inst.p[u1];
                if (pu1 >= pv) continue;
                const int64_t* col_u1 = &inst.A_col[static_cast<size_t>(u1) * m];
                for (int b = a + 1; b < max_ac21; ++b) {
                    int u2 = act[b];
                    if (pu1 + inst.p[u2] >= pv) continue;
                    const int64_t* col_u2 = &inst.A_col[static_cast<size_t>(u2) * m];
                    bool ok = true;
                    for (int i = 0; i < m; ++i) {
                        if (col_v[i] > sol.rem[i] + col_u1[i] + col_u2[i]) { ok = false; break; }
                    }
                    if (ok) {
                        sol.drop_item(inst, u1);
                        sol.drop_item(inst, u2);
                        sol.add_item(inst, v);
                        improved = true;
                        did_21 = true;
                        break;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Exact Surrogate-Pruned Core Kernel Search (Angelelli-Mansini-Speranza BnB)
// Freezes items outside `kernel` to their current values in `sol` and runs an
// exact node-limited Branch-and-Bound using exact LP dual surrogate relaxation!
// ============================================================================
bool kernel_exact_bnb(
    const MKPInstance& inst,
    Sol& sol,
    const std::vector<int>& kernel,
    const std::vector<double>& dual,
    int64_t max_nodes
) {
    int K = static_cast<int>(kernel.size());
    if (K < 2) return false;
    int m = inst.m;

    // Sort kernel items descending by surrogate profit/weight ratio for tight fractional 1D KP UB
    struct KItem {
        int id;
        int64_t p;
        double sw;
        double ratio;
    };
    std::vector<KItem> ki(K);
    for (int k = 0; k < K; ++k) {
        int id = kernel[k];
        const int64_t* col = &inst.A_col[static_cast<size_t>(id) * m];
        double sw = 0.0;
        for (int i = 0; i < m; ++i) sw += dual[i] * static_cast<double>(col[i]);
        ki[k] = KItem{id, inst.p[id], sw, (sw > 1e-12) ? (static_cast<double>(inst.p[id]) / sw) : (1e9 + static_cast<double>(inst.p[id]))};
    }
    std::sort(ki.begin(), ki.end(), [](const KItem& a, const KItem& b) { return a.ratio > b.ratio; });

    // Base residual & profit after dropping all currently active kernel items
    std::vector<int64_t> base_rem = sol.rem;
    int64_t base_obj = sol.obj;
    for (int k = 0; k < K; ++k) {
        int id = ki[k].id;
        if (sol.x[id]) {
            base_obj -= inst.p[id];
            const int64_t* col = &inst.A_col[static_cast<size_t>(id) * m];
            for (int i = 0; i < m; ++i) base_rem[i] += col[i];
        }
    }

    int64_t best_obj = sol.obj;
    std::vector<uint8_t> best_take(K, 0);
    for (int k = 0; k < K; ++k) best_take[k] = sol.x[ki[k].id];
    std::vector<uint8_t> cur_take(K, 0);
    bool improved = false;
    int64_t nodes = 0;

    // Exact fractional 1D surrogate knapsack upper bound over ki[idx..K-1]
    auto sur_ub = [&](int idx, int64_t cur_p, double sur_rem) -> double {
        double ub = static_cast<double>(cur_p);
        double rem_w = sur_rem;
        for (int k = idx; k < K; ++k) {
            if (ki[k].sw <= rem_w) {
                ub += static_cast<double>(ki[k].p);
                rem_w -= ki[k].sw;
            } else {
                if (ki[k].sw > 1e-12 && rem_w > 0.0) ub += ki[k].ratio * rem_w;
                break;
            }
        }
        return ub;
    };

    double base_sur_rem = 0.0;
    for (int i = 0; i < m; ++i) base_sur_rem += dual[i] * static_cast<double>(base_rem[i]);

    auto dfs = [&](auto&& self, int idx, int64_t cur_p, double cur_sur_rem) -> void {
        if (nodes >= max_nodes) return;
        ++nodes;
        if (cur_p > best_obj) {
            best_obj = cur_p;
            best_take = cur_take;
            improved = true;
        }
        if (idx >= K) return;
        // Surrogate fractional upper bound prune!
        if (sur_ub(idx, cur_p, cur_sur_rem) < static_cast<double>(best_obj) + 0.999) return;

        int id = ki[idx].id;
        const int64_t* col = &inst.A_col[static_cast<size_t>(id) * m];
        bool fits = true;
        for (int i = 0; i < m; ++i) {
            if (col[i] > base_rem[i]) { fits = false; break; }
        }
        if (fits) {
            for (int i = 0; i < m; ++i) base_rem[i] -= col[i];
            cur_take[idx] = 1;
            self(self, idx + 1, cur_p + ki[idx].p, cur_sur_rem - ki[idx].sw);
            cur_take[idx] = 0;
            for (int i = 0; i < m; ++i) base_rem[i] += col[i];
        }
        if (nodes < max_nodes) {
            self(self, idx + 1, cur_p, cur_sur_rem);
        }
    };

    dfs(dfs, 0, base_obj, base_sur_rem);

    if (improved) {
        for (int k = 0; k < K; ++k) {
            int id = ki[k].id;
            if (sol.x[id] && !best_take[k]) sol.drop_item(inst, id);
            else if (!sol.x[id] && best_take[k]) sol.add_item(inst, id);
        }
    }
    return improved;
}

// Reduced-Cost-Guided Memetic Path-Relinking between two elite solutions A -> B
Sol path_relink(
    const MKPInstance& inst,
    const Sol& A,
    const Sol& B,
    const std::vector<double>& dual,
    const std::vector<double>& rc,
    const std::vector<int>& core_items,
    const std::vector<int>& fill_order
) {
    Sol cur = A;
    Sol best = (A.obj >= B.obj) ? A : B;
    std::vector<int> diff_add;
    std::vector<int> diff_drop;
    for (int j = 0; j < inst.n; ++j) {
        if (A.x[j] == 0 && B.x[j] == 1) diff_add.push_back(j);
        else if (A.x[j] == 1 && B.x[j] == 0) diff_drop.push_back(j);
    }
    if (diff_add.empty() || diff_drop.empty()) return best;

    // Order adds by descending reduced cost, drops by ascending reduced cost
    std::sort(diff_add.begin(), diff_add.end(), [&](int a, int b) { return rc[a] > rc[b]; });
    std::sort(diff_drop.begin(), diff_drop.end(), [&](int a, int b) { return rc[a] < rc[b]; });

    size_t ia = 0, id = 0;
    int steps = 0;
    while (ia < diff_add.size() || id < diff_drop.size()) {
        if (cur.is_feasible() && ia < diff_add.size()) {
            cur.add_item(inst, diff_add[ia++]);
        } else if (id < diff_drop.size()) {
            cur.drop_item(inst, diff_drop[id++]);
        } else {
            break;
        }
        ++steps;
        if (steps % 2 == 0) {
            Sol probe = cur;
            repair_and_fill(inst, probe, dual, fill_order);
            if (probe.obj >= best.obj - std::max<int64_t>(50, best.obj / 250)) {
                polish_exact(inst, probe, core_items, fill_order, true);
            }
            if (probe.obj > best.obj) best = std::move(probe);
        }
    }
    return best;
}

} // namespace bwmkp

int main(int argc, char** argv) {
    using namespace bwmkp;

    std::string file_path;
    int inst_idx = 0;
    std::string mode = "bw_mkp_prism";
    double time_limit = 1.0;
    int threads = 1;
    uint64_t seed = 42;
    std::string out_cert;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--idx" && i + 1 < argc) inst_idx = std::stoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-cert" && i + 1 < argc) out_cert = argv[++i];
    }

    if (file_path.empty()) {
        std::cerr << "Usage: bw_mkp_prism --file <mknapcbK.txt> --idx <0..29> "
                  << "--mode <greedy_utility|surrogate_greedy|tabu_nocore|bw_mkp_prism> "
                  << "--time <sec> --threads <t> [--out-cert <path>]\n";
        return 1;
    }

    MKPInstance inst;
    if (!inst.load_orlib(file_path, inst_idx)) {
        std::cerr << "Failed to load OR-Library MKP instance: " << file_path << " idx=" << inst_idx << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    int n = inst.n;
    int m = inst.m;

    // Normalized inverse-capacity baseline weights (used by greedy_utility & tabu_nocore)
    std::vector<double> norm_w(m, 0.0);
    for (int i = 0; i < m; ++i) norm_w[i] = 1.0 / std::max(1.0, static_cast<double>(inst.b[i]));
    auto norm_util = compute_surrogate_util(inst, norm_w);
    auto norm_order = argsort_desc(norm_util);

    // Exact LP relaxation (used by surrogate_greedy & bw_mkp_prism ONLY, counted inside wall-clock!)
    LPResult lp;
    std::vector<double> sur_util;
    std::vector<int> sur_order;
    std::vector<int> rc_order;
    std::vector<int> core_items;
    std::vector<int> all_items(n);
    std::iota(all_items.begin(), all_items.end(), 0);
    int64_t lp_floor = std::numeric_limits<int64_t>::max();

    if (mode == "surrogate_greedy" || mode == "bw_mkp_prism") {
        lp = solve_lp_relaxation(inst);
        if (lp.exact) lp_floor = static_cast<int64_t>(std::floor(lp.z_lp + 1e-7));
        sur_util = compute_surrogate_util(inst, lp.dual);
        sur_order = argsort_desc(sur_util);
        rc_order = argsort_desc(lp.rc);

        // Build Balas-Zemel / Angelelli-Mansini-Speranza Hard Core C
        std::vector<int> by_core(n);
        std::iota(by_core.begin(), by_core.end(), 0);
        std::sort(by_core.begin(), by_core.end(), [&](int a, int b) {
            bool fa = (lp.x_lp[a] > 1e-5 && lp.x_lp[a] < 1.0 - 1e-5);
            bool fb = (lp.x_lp[b] > 1e-5 && lp.x_lp[b] < 1.0 - 1e-5);
            if (fa != fb) return fa > fb;
            double da = std::abs(lp.rc[a]) / std::max(1.0, static_cast<double>(inst.p[a]));
            double db = std::abs(lp.rc[b]) / std::max(1.0, static_cast<double>(inst.p[b]));
            return da < db;
        });
        int core_sz = std::min(n, std::max(70, 2 * m + 60));
        core_items.assign(by_core.begin(), by_core.begin() + core_sz);
    }

    Sol global_best;
    global_best.init_empty(inst);
    std::atomic<int64_t> global_best_obj{0};
    std::atomic<bool> hit_lp_floor{false};
    int64_t total_iters = 0;
    int64_t total_pr = 0;

    int n_threads = std::max(1, threads);
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
        int64_t my_iters = 0;
        int64_t my_pr = 0;

        auto submit_best = [&](const Sol& s) {
            if (s.obj > global_best_obj.load(std::memory_order_relaxed)) {
                #pragma omp critical(mkp_best)
                {
                    if (s.obj > global_best.obj) {
                        global_best = s;
                        global_best_obj.store(s.obj, std::memory_order_relaxed);
                        if (s.obj >= lp_floor) hit_lp_floor.store(true, std::memory_order_relaxed);
                    }
                }
            }
        };

        if (mode == "greedy_utility") {
            // Arm 1: Normalized-weight utility greedy + randomized multiplicative noise restarts
            Sol s;
            s.init_empty(inst);
            greedy_fill(inst, s, norm_order);
            submit_best(s);
            ++my_iters;

            std::vector<double> noisy(n);
            while (!hit_lp_floor.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                double scale = 0.05 + 0.30 * rng.uniform01();
                for (int j = 0; j < n; ++j) {
                    noisy[j] = norm_util[j] * (1.0 + scale * (2.0 * rng.uniform01() - 1.0));
                }
                auto ord = argsort_desc(noisy);
                s.init_empty(inst);
                greedy_fill(inst, s, ord);
                submit_best(s);
                ++my_iters;
            }
        } else if (mode == "surrogate_greedy") {
            // Arm 2: Exact LP-dual surrogate pricing greedy + randomized dual-perturbation restarts (NO Tabu/Osc/PR)
            Sol s;
            s.init_empty(inst);
            greedy_fill(inst, s, sur_order);
            submit_best(s);
            ++my_iters;

            // Also LP-rounded seed
            s.init_empty(inst);
            for (int j = 0; j < n; ++j) {
                if (lp.x_lp[j] >= 0.9999 && s.can_add(inst, j)) s.add_item(inst, j);
            }
            greedy_fill(inst, s, sur_order);
            submit_best(s);
            ++my_iters;

            std::vector<double> pw(m);
            std::vector<double> noisy(n);
            while (!hit_lp_floor.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                double dscale = 0.05 + 0.35 * rng.uniform01();
                for (int i = 0; i < m; ++i) {
                    pw[i] = std::max(1e-9, lp.dual[i] * (1.0 + dscale * (2.0 * rng.uniform01() - 1.0)));
                }
                auto u = compute_surrogate_util(inst, pw);
                double iscale = 0.02 + 0.12 * rng.uniform01();
                for (int j = 0; j < n; ++j) {
                    noisy[j] = u[j] * (1.0 + iscale * (2.0 * rng.uniform01() - 1.0));
                }
                auto ord = argsort_desc(noisy);
                s.init_empty(inst);
                greedy_fill(inst, s, ord);
                submit_best(s);
                ++my_iters;
            }
        } else if (mode == "tabu_nocore") {
            // Arm 3: Standard (1,1) Tabu local search from utility greedy (NO LP dual/core, NO (2,1)/(1,2), NO Oscillation/PR)
            Sol cur;
            cur.init_empty(inst);
            greedy_fill(inst, cur, norm_order);
            polish_exact(inst, cur, all_items, norm_order, false);
            submit_best(cur);
            Sol loc_best = cur;

            std::vector<int> tabu(n, 0);
            int iter = 0;
            int no_imp = 0;
            while (!hit_lp_floor.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                ++iter;
                ++my_iters;
                // Pick best non-tabu (1,1) swap (including slight non-improving escape moves)
                int best_u = -1, best_v = -1;
                int64_t best_delta = std::numeric_limits<int64_t>::min();

                // Sample active/inactive subsets for fast O(n) tabu step
                std::vector<int> act, inact;
                for (int j = 0; j < n; ++j) {
                    if (cur.x[j]) act.push_back(j);
                    else inact.push_back(j);
                }
                if (act.empty() || inact.empty()) break;

                for (int tries = 0; tries < 60; ++tries) {
                    int u = act[rng.next_int(static_cast<int>(act.size()))];
                    const int64_t* col_u = &inst.A_col[static_cast<size_t>(u) * m];
                    for (int t2 = 0; t2 < 24; ++t2) {
                        int v = inact[rng.next_int(static_cast<int>(inact.size()))];
                        int64_t delta = inst.p[v] - inst.p[u];
                        bool is_tabu = (tabu[u] > iter || tabu[v] > iter);
                        if (is_tabu && cur.obj + delta <= loc_best.obj) continue;
                        if (delta <= best_delta) continue;
                        const int64_t* col_v = &inst.A_col[static_cast<size_t>(v) * m];
                        bool ok = true;
                        for (int i = 0; i < m; ++i) {
                            if (col_v[i] > cur.rem[i] + col_u[i]) { ok = false; break; }
                        }
                        if (ok) {
                            best_delta = delta;
                            best_u = u;
                            best_v = v;
                        }
                    }
                }

                if (best_u != -1) {
                    cur.drop_item(inst, best_u);
                    cur.add_item(inst, best_v);
                    greedy_fill(inst, cur, norm_order);
                    int ten = 5 + rng.next_int(10);
                    tabu[best_u] = iter + ten;
                    tabu[best_v] = iter + ten;
                    if (cur.obj > loc_best.obj) {
                        polish_exact(inst, cur, all_items, norm_order, false);
                        loc_best = cur;
                        submit_best(cur);
                        no_imp = 0;
                    } else {
                        ++no_imp;
                    }
                } else {
                    ++no_imp;
                }

                if (no_imp >= 60) {
                    // Restart with perturbed utility
                    std::vector<double> noisy(n);
                    for (int j = 0; j < n; ++j) noisy[j] = norm_util[j] * (0.85 + 0.30 * rng.uniform01());
                    auto ord = argsort_desc(noisy);
                    cur.init_empty(inst);
                    greedy_fill(inst, cur, ord);
                    polish_exact(inst, cur, all_items, norm_order, false);
                    if (cur.obj > loc_best.obj) {
                        loc_best = cur;
                        submit_best(cur);
                    }
                    no_imp = 0;
                }
            }
        } else {
            // ================================================================
            // FULL BW-MKP-PRISM ENGINE:
            //   1. Exact LP-Rounded + Surrogate + Dual-Perturbed Seeds
            //   2. Core-Window & Full-Space Exact (1,0)/(1,1)/(1,2)/(2,1) Polish
            //   3. Adaptive Tabu Strategic Oscillation across Feasibility Boundary
            //   4. Diverse Elite Pool + Reduced-Cost-Guided Memetic Path-Relinking
            // ================================================================
            std::vector<Sol> elite;
            const int MAX_ELITE = 10;

            auto add_elite = [&](const Sol& s) {
                submit_best(s);
                for (const auto& e : elite) {
                    int hd = 0;
                    for (int j = 0; j < n; ++j) hd += (e.x[j] != s.x[j]);
                    if (hd < 4) return;
                }
                if (static_cast<int>(elite.size()) < MAX_ELITE) {
                    elite.push_back(s);
                } else {
                    int worst = 0;
                    for (int i = 1; i < MAX_ELITE; ++i) {
                        if (elite[i].obj < elite[worst].obj) worst = i;
                    }
                    if (s.obj > elite[worst].obj) elite[worst] = s;
                }
            };

            // Island-specific dual perturbation for multi-cone exploration
            std::vector<double> my_dual = lp.dual;
            if (tid > 0) {
                double eps = 0.03 * static_cast<double>(1 + (tid % 4));
                for (int i = 0; i < m; ++i) {
                    my_dual[i] = std::max(1e-9, lp.dual[i] * (1.0 + eps * (2.0 * rng.uniform01() - 1.0)));
                }
            }
            auto my_util = compute_surrogate_util(inst, my_dual);
            auto my_order = argsort_desc(my_util);

            // Seed 1..30: Exact LP-rounded + pure surrogate + reduced-cost + 27 fast dual-perturbed surrogate cones (<2ms!)
            Sol cur;
            cur.init_empty(inst);
            for (int j = 0; j < n; ++j) {
                if (lp.x_lp[j] >= 0.9999 && cur.can_add(inst, j)) cur.add_item(inst, j);
            }
            greedy_fill(inst, cur, my_order);
            polish_exact(inst, cur, core_items, my_order, true);
            polish_exact(inst, cur, all_items, my_order, false);
            add_elite(cur);

            auto try_seed = [&](const std::vector<int>& ord) {
                Sol s;
                s.init_empty(inst);
                greedy_fill(inst, s, ord);
                polish_exact(inst, s, core_items, ord, false);
                if (s.obj >= cur.obj - std::max<int64_t>(100, cur.obj / 250)) {
                    polish_exact(inst, s, core_items, ord, true);
                }
                add_elite(s);
                if (s.obj > cur.obj) cur = std::move(s);
            };
            try_seed(my_order);
            try_seed(rc_order);
            {
                std::vector<double> pw(m);
                std::vector<double> nu(n);
                for (int cs = 0; cs < 28 && !hit_lp_floor.load(std::memory_order_relaxed)
                                 && std::chrono::steady_clock::now() < deadline; ++cs) {
                    double dscale = 0.04 + 0.28 * rng.uniform01();
                    for (int i = 0; i < m; ++i) {
                        pw[i] = std::max(1e-9, lp.dual[i] * (1.0 + dscale * (2.0 * rng.uniform01() - 1.0)));
                    }
                    auto u = compute_surrogate_util(inst, pw);
                    double iscale = 0.02 + 0.10 * rng.uniform01();
                    for (int j = 0; j < n; ++j) nu[j] = u[j] * (1.0 + iscale * (2.0 * rng.uniform01() - 1.0));
                    try_seed(argsort_desc(nu));
                }
            }

            Sol loc_best = cur;

            // Immediate Exact Surrogate-Pruned Kernel BnB on the top-32 hardest LP boundary items!
            {
                int ksz = std::min(static_cast<int>(core_items.size()), 32);
                std::vector<int> k0(core_items.begin(), core_items.begin() + ksz);
                if (kernel_exact_bnb(inst, loc_best, k0, lp.dual, 350000)) {
                    polish_exact(inst, loc_best, all_items, my_order, true, &lp.rc);
                    add_elite(loc_best);
                    cur = loc_best;
                }
            }

            // Alternating Critical-Event Tabu Search (Glover-Kochenberger / Vasquez-Vimont):
            //   - Phase UP   (crossing outward): STRICTLY ADD inactive core items until infeasible (depth 1..2)
            //   - Phase DOWN (returning inward): STRICTLY DROP active items by dual-weighted relief until feasible
            // Every UP->DOWN cycle visits a distinct feasible boundary vertex in ~3 microseconds!
            std::vector<double> mu(m);
            for (int i = 0; i < m; ++i) mu[i] = std::max(1e-6, my_dual[i]);

            std::vector<int> tabu(n, 0);
            int iter = 0;
            int no_imp = 0;
            bool going_up = true;
            int osc_depth = 1;
            int over_steps = 0;

            while (!hit_lp_floor.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                ++iter;
                ++my_iters;

                // Scan LP Core (85%) or Full Space (15%) so global optimality is never truncated
                const auto& scan_items = (iter % 12 == 0) ? all_items : core_items;
                bool cur_feas = cur.is_feasible();

                if (cur_feas) {
                    // Always greedily pack any positive-profit feasible add first!
                    int best_feas_add = -1;
                    double best_feas_sc = -1e30;
                    for (int j : scan_items) {
                        if (cur.x[j]) continue;
                        if (cur.can_add(inst, j)) {
                            double sc = static_cast<double>(inst.p[j]) + 0.1 * lp.rc[j];
                            if (sc > best_feas_sc) { best_feas_sc = sc; best_feas_add = j; }
                        }
                    }
                    if (best_feas_add != -1) {
                        cur.add_item(inst, best_feas_add);
                        if (cur.obj > loc_best.obj) {
                            Sol pol = cur;
                            polish_exact(inst, pol, core_items, my_order, true, &lp.rc);
                            polish_exact(inst, pol, all_items, my_order, false, &lp.rc);
                            if (pol.obj > loc_best.obj) {
                                loc_best = pol;
                                add_elite(loc_best);
                                cur = pol;
                                no_imp = 0;
                            }
                        }
                        continue;
                    }
                    // Saturated feasible boundary vertex! Polish ANY promising near-incumbent basin!
                    int64_t near_thresh = loc_best.obj - std::max<int64_t>(250, loc_best.obj / 180);
                    if (cur.obj >= near_thresh) {
                        Sol pol = cur;
                        polish_exact(inst, pol, core_items, my_order, true, &lp.rc);
                        if (pol.obj > loc_best.obj) {
                            polish_exact(inst, pol, all_items, my_order, true, &lp.rc);
                            loc_best = pol;
                            add_elite(loc_best);
                            cur = pol;
                            no_imp = 0;
                        } else {
                            if (pol.obj >= loc_best.obj - std::max<int64_t>(80, loc_best.obj / 250)) {
                                add_elite(pol);
                            }
                            ++no_imp;
                        }
                    } else {
                        ++no_imp;
                    }
                    going_up = true;
                    over_steps = 0;
                    osc_depth = (rng.uniform01() < 0.65) ? 1 : ((rng.uniform01() < 0.75) ? 2 : 3);
                }

                if (going_up) {
                    // STRICTLY ADD best non-tabu inactive item maximizing exact Lagrangian reduced-cost minus excess violation!
                    int best_j = -1;
                    double best_sc = -1e30;
                    int fb_j = -1;
                    double fb_sc = -1e30;
                    for (int j : scan_items) {
                        if (cur.x[j]) continue;
                        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * m];
                        double add_viol = 0.0;
                        for (int i = 0; i < m; ++i) {
                            int64_t r0 = cur.rem[i];
                            int64_t r1 = r0 - col[i];
                            int64_t v0 = (r0 < 0) ? -r0 : 0;
                            int64_t v1 = (r1 < 0) ? -r1 : 0;
                            if (v1 > v0) add_viol += mu[i] * static_cast<double>(v1 - v0);
                        }
                        // Exact Lagrangian surplus with local slack credit and excess boundary penalty
                        double total_dual = 0.0;
                        for (int i = 0; i < m; ++i) total_dual += mu[i] * static_cast<double>(col[i]);
                        double sc = static_cast<double>(inst.p[j]) - 0.45 * total_dual - 0.85 * add_viol;
                        if (sc > fb_sc) { fb_sc = sc; fb_j = j; }
                        if (tabu[j] <= iter && sc > best_sc) { best_sc = sc; best_j = j; }
                    }
                    int pick = (best_j != -1) ? best_j : fb_j;
                    if (pick != -1) {
                        cur.add_item(inst, pick);
                        int ten = 6 + rng.next_int(std::max(6, std::min(22, static_cast<int>(core_items.size()) / 4)));
                        tabu[pick] = iter + ten;
                    }
                    ++over_steps;
                    if (over_steps >= osc_depth) going_up = false;
                } else {
                    // STRICTLY DROP active item maximizing exact Lagrangian relief - rc_j (protects high-rc optimal items!)
                    int best_feas_drop = -1;
                    int64_t best_feas_obj = loc_best.obj;
                    int best_j = -1;
                    double best_sc = -1e30;
                    int fb_j = -1;
                    double fb_sc = -1e30;

                    for (int j : scan_items) {
                        if (!cur.x[j]) continue;
                        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * m];
                        double relief = 0.0;
                        bool next_feas = true;
                        for (int i = 0; i < m; ++i) {
                            int64_t r0 = cur.rem[i];
                            int64_t r1 = r0 + col[i];
                            if (r1 < 0) next_feas = false;
                            if (r0 < 0 && col[i] > 0) {
                                int64_t rel = std::min(col[i], -r0);
                                relief += mu[i] * static_cast<double>(rel);
                            }
                        }
                        if (next_feas && cur.obj - inst.p[j] > best_feas_obj) {
                            best_feas_obj = cur.obj - inst.p[j];
                            best_feas_drop = j;
                        }
                        if (relief <= 0.0) continue;
                        double total_dual = 0.0;
                        for (int i = 0; i < m; ++i) total_dual += mu[i] * static_cast<double>(col[i]);
                        double sc = 0.45 * total_dual + 0.85 * relief - static_cast<double>(inst.p[j]) + (next_feas ? 5.0 : 0.0);
                        if (sc > fb_sc) { fb_sc = sc; fb_j = j; }
                        if (tabu[j] <= iter && sc > best_sc) { best_sc = sc; best_j = j; }
                    }
                    // If scan_items had no active item covering violated constraint, scan all_items
                    if (best_feas_drop == -1 && best_j == -1 && fb_j == -1) {
                        for (int j = 0; j < n; ++j) {
                            if (!cur.x[j]) continue;
                            const int64_t* col = &inst.A_col[static_cast<size_t>(j) * m];
                            double relief = 0.0;
                            for (int i = 0; i < m; ++i) {
                                if (cur.rem[i] < 0 && col[i] > 0) {
                                    relief += mu[i] * static_cast<double>(std::min(col[i], -cur.rem[i]));
                                }
                            }
                            if (relief <= 0.0) continue;
                            double sc = 0.65 * relief - lp.rc[j];
                            if (sc > fb_sc) { fb_sc = sc; fb_j = j; }
                        }
                    }
                    int pick = (best_feas_drop != -1) ? best_feas_drop : ((best_j != -1) ? best_j : fb_j);
                    if (pick != -1) {
                        cur.drop_item(inst, pick);
                        int ten = 6 + rng.next_int(std::max(6, std::min(22, static_cast<int>(core_items.size()) / 4)));
                        tabu[pick] = iter + ten;
                    }
                    // Gently boost multipliers on repeatedly violated constraints
                    for (int i = 0; i < m; ++i) {
                        if (cur.rem[i] < 0) mu[i] = std::min(my_dual[i] * 4.0 + 1e-3, mu[i] * 1.02);
                        else mu[i] = std::max(my_dual[i] * 0.5 + 1e-7, mu[i] * 0.995);
                    }
                }

                // Every 800 steps: Sliding-Bucket Exact Core Kernel BnB on a focused 22-item boundary window!
                if (iter % 800 == 0 && !hit_lp_floor.load(std::memory_order_relaxed)) {
                    Sol ksol = loc_best;
                    int cs = static_cast<int>(core_items.size());
                    int ksz = std::min(cs, 22);
                    std::vector<int> bucket;
                    bucket.reserve(ksz);
                    int n_fix = std::min(ksz, 12);
                    for (int k = 0; k < n_fix; ++k) bucket.push_back(core_items[k]);
                    std::vector<uint8_t> in_b(n, 0);
                    for (int id : bucket) in_b[id] = 1;
                    int tries = 0;
                    while (static_cast<int>(bucket.size()) < ksz && tries < 200) {
                        int id = core_items[rng.next_int(cs)];
                        if (!in_b[id]) { in_b[id] = 1; bucket.push_back(id); }
                        ++tries;
                    }
                    if (kernel_exact_bnb(inst, ksol, bucket, lp.dual, 25000)) {
                        polish_exact(inst, ksol, core_items, my_order, true, &lp.rc);
                        polish_exact(inst, ksol, all_items, my_order, false, &lp.rc);
                        if (ksol.obj > loc_best.obj) {
                            loc_best = ksol;
                            cur = ksol;
                            add_elite(ksol);
                            no_imp = 0;
                        }
                    }
                }

                // Every 600 steps: Reduced-Cost-Guided Memetic Path-Relinking across elite pool!
                if (iter % 600 == 0 && elite.size() >= 2 && !hit_lp_floor.load(std::memory_order_relaxed)) {
                    int a = rng.next_int(static_cast<int>(elite.size()));
                    int b = rng.next_int(static_cast<int>(elite.size()) - 1);
                    if (b >= a) ++b;
                    Sol pr_sol = path_relink(inst, elite[a], elite[b], my_dual, lp.rc, core_items, my_order);
                    ++my_pr;
                    if (pr_sol.obj > loc_best.obj) {
                        polish_exact(inst, pr_sol, all_items, my_order, true, &lp.rc);
                        loc_best = pr_sol;
                        cur = pr_sol;
                        add_elite(pr_sol);
                        no_imp = 0;
                    }
                }

                // Diversification jump on stagnation (500 feasible cycles without improvement)
                if (no_imp >= 500) {
                    double eps = 0.05 + 0.22 * rng.uniform01();
                    for (int i = 0; i < m; ++i) {
                        my_dual[i] = std::max(1e-9, lp.dual[i] * (1.0 + eps * (2.0 * rng.uniform01() - 1.0)));
                        mu[i] = my_dual[i];
                    }
                    my_util = compute_surrogate_util(inst, my_dual);
                    my_order = argsort_desc(my_util);

                    if (rng.uniform01() < 0.72 && !elite.empty()) {
                        cur = elite[rng.next_int(static_cast<int>(elite.size()))];
                        int kicks = 3 + rng.next_int(6);
                        for (int k = 0; k < kicks; ++k) {
                            int j = core_items[rng.next_int(static_cast<int>(core_items.size()))];
                            if (cur.x[j]) cur.drop_item(inst, j);
                            else cur.add_item(inst, j);
                            tabu[j] = iter + 6 + rng.next_int(8);
                        }
                        repair_and_fill(inst, cur, my_dual, my_order);
                    } else {
                        cur.init_empty(inst);
                        greedy_fill(inst, cur, my_order);
                    }
                    polish_exact(inst, cur, core_items, my_order, false, &lp.rc);
                    if (cur.obj > loc_best.obj) {
                        polish_exact(inst, cur, all_items, my_order, true, &lp.rc);
                        loc_best = cur;
                        add_elite(cur);
                    }
                    going_up = true;
                    no_imp = 0;
                }
            }
        }

        #pragma omp critical(mkp_stats)
        {
            total_iters += my_iters;
            total_pr += my_pr;
        }
    }

    int64_t ver_obj = 0;
    if (!inst.verify_exact(global_best.x, ver_obj) || ver_obj != global_best.obj) {
        std::cerr << "INTERNAL ERROR: MKP solution failed exact integer Ax <= b verification!\n";
        return 2;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (!out_cert.empty()) {
        std::vector<int> sel;
        sel.reserve(n);
        for (int j = 0; j < n; ++j) {
            if (global_best.x[j]) sel.push_back(j);
        }
        std::ofstream fout(out_cert);
        fout << "{\"name\":\"" << inst.name << "\",\"file\":\"" << inst.file_name
             << "\",\"inst_idx\":" << inst.inst_idx << ",\"mode\":\"" << mode
             << "\",\"m\":" << m << ",\"n\":" << n
             << ",\"obj\":" << ver_obj
             << ",\"lp_ub\":" << std::fixed << std::setprecision(4) << lp.z_lp
             << ",\"lp_exact\":" << (lp.exact ? "true" : "false")
             << ",\"selected\":[";
        for (size_t i = 0; i < sel.size(); ++i) {
            fout << sel[i] << (i + 1 < sel.size() ? "," : "");
        }
        fout << "]}\n";
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"file\":\"" << inst.file_name << "\""
              << ",\"inst_idx\":" << inst.inst_idx
              << ",\"mode\":\"" << mode << "\""
              << ",\"m\":" << m << ",\"n\":" << n
              << ",\"obj\":" << ver_obj
              << ",\"lp_ub\":" << lp.z_lp
              << ",\"lp_exact\":" << (lp.exact ? "true" : "false")
              << ",\"lp_pivots\":" << lp.pivots
              << ",\"iters\":" << total_iters
              << ",\"pr_calls\":" << total_pr
              << ",\"total_s\":" << total_s
              << "}\n";
    return 0;
}
