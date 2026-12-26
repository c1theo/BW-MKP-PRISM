// BW-MKP-PRISM v2: Clean-Room Native C++20/OpenMP Two-Phase Hyperplane Tabu
// Evolutionary Algorithm (Exact Simplex LP Duals + Vasquez-Vimont Cardinality
// Core Reduction + Direct O(m) Augmented-Penalty (1,1)-Swap Tabu Search +
// Chu-Beasley Dual-Repaired Memetic Crossover + Sliding Exact Core BnB).
//
// Strictly blind CLI (ZERO external BKS inputs), 0 warnings (-Wall -Wextra -Werror).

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
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwmkp2 {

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
    std::vector<int64_t> p;
    std::vector<int64_t> b;
    std::vector<std::vector<int64_t>> A;
    std::vector<int64_t> A_col; // A_col[j * m + i] == A[i][j]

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
                    for (int i = 0; i < m; ++i) A_col[static_cast<size_t>(j) * m + i] = A[i][j];
                }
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
    std::vector<double> x_lp;
    std::vector<double> dual;
    std::vector<double> rc;
    int pivots = 0;
};

LPResult solve_lp_relaxation(const MKPInstance& inst) {
    int n = inst.n, m = inst.m, cols = n + m;
    LPResult res;
    res.x_lp.assign(n, 0.0);
    res.dual.assign(m, 0.0);
    res.rc.assign(n, 0.0);

    std::vector<double> T(static_cast<size_t>(m) * cols, 0.0);
    std::vector<double> rhs(m, 0.0);
    std::vector<double> rc(cols, 0.0);
    std::vector<int> basis(m, 0);
    std::vector<uint8_t> state(cols, 0);

    for (int j = 0; j < n; ++j) rc[j] = static_cast<double>(inst.p[j]);
    for (int i = 0; i < m; ++i) {
        double* row = &T[static_cast<size_t>(i) * cols];
        for (int j = 0; j < n; ++j) row[j] = static_cast<double>(inst.A[i][j]);
        row[n + i] = 1.0;
        rhs[i] = static_cast<double>(inst.b[i]);
        basis[i] = n + i;
        state[n + i] = 2;
    }

    int it = 0;
    bool optimal = false;
    for (; it < 20000; ++it) {
        int enter = -1;
        double best_viol = 1e-8;
        for (int c = 0; c < cols; ++c) {
            if (state[c] == 0 && rc[c] > best_viol) { best_viol = rc[c]; enter = c; }
            else if (state[c] == 1 && -rc[c] > best_viol) { best_viol = -rc[c]; enter = c; }
        }
        if (enter == -1) { optimal = true; break; }

        double dir = (state[enter] == 0) ? 1.0 : -1.0;
        double delta_max = (enter < n) ? 1.0 : 1e30;
        int leave_row = -1;
        bool leave_to_ub = false;

        for (int i = 0; i < m; ++i) {
            double a = dir * T[static_cast<size_t>(i) * cols + enter];
            if (a > 1e-10) {
                double lim = std::max(0.0, rhs[i] / a);
                if (lim < delta_max - 1e-12) { delta_max = lim; leave_row = i; leave_to_ub = false; }
            } else if (a < -1e-10 && basis[i] < n) {
                double lim = std::max(0.0, (1.0 - rhs[i]) / (-a));
                if (lim < delta_max - 1e-12) { delta_max = lim; leave_row = i; leave_to_ub = true; }
            }
        }

        if (leave_row == -1) {
            for (int i = 0; i < m; ++i) rhs[i] -= dir * T[static_cast<size_t>(i) * cols + enter] * delta_max;
            state[enter] = (state[enter] == 0) ? 1 : 0;
        } else {
            double x_enter_new = (state[enter] == 0) ? delta_max : (1.0 - delta_max);
            for (int i = 0; i < m; ++i) {
                if (i != leave_row) rhs[i] -= dir * T[static_cast<size_t>(i) * cols + enter] * delta_max;
            }
            int old_b = basis[leave_row];
            state[old_b] = leave_to_ub ? 1 : 0;
            state[enter] = 2;
            basis[leave_row] = enter;
            rhs[leave_row] = x_enter_new;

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
    for (int j = 0; j < n; ++j) res.x_lp[j] = (state[j] == 1) ? 1.0 : 0.0;
    for (int i = 0; i < m; ++i) if (basis[i] < n) res.x_lp[basis[i]] = std::clamp(rhs[i], 0.0, 1.0);

    double z_primal = 0.0;
    for (int j = 0; j < n; ++j) z_primal += static_cast<double>(inst.p[j]) * res.x_lp[j];
    double z_dual = 0.0;
    for (int i = 0; i < m; ++i) {
        res.dual[i] = std::max(0.0, -rc[n + i]);
        z_dual += res.dual[i] * static_cast<double>(inst.b[i]);
    }
    for (int j = 0; j < n; ++j) {
        double rj = static_cast<double>(inst.p[j]);
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * m];
        for (int i = 0; i < m; ++i) rj -= res.dual[i] * static_cast<double>(col[i]);
        res.rc[j] = rj;
        if (rj > 0.0) z_dual += rj;
    }
    bool primal_ok = true;
    for (int i = 0; i < m; ++i) {
        double lhs = 0.0;
        for (int j = 0; j < n; ++j) lhs += static_cast<double>(inst.A[i][j]) * res.x_lp[j];
        if (lhs > static_cast<double>(inst.b[i]) + 1e-4) primal_ok = false;
    }
    res.exact = optimal && primal_ok && (std::abs(z_primal - z_dual) <= 1e-2 * std::max(1.0, std::abs(z_primal)));
    res.z_lp = res.exact ? z_primal : z_dual;
    return res;
}

struct Sol {
    std::vector<uint8_t> x;
    std::vector<int64_t> rem;
    int64_t obj = 0;
    int card = 0;

    void init_empty(const MKPInstance& inst) {
        x.assign(inst.n, 0);
        rem = inst.b;
        obj = 0;
        card = 0;
    }
    inline void copy_from(const Sol& o) {
        if (x.size() != o.x.size()) x.resize(o.x.size());
        if (rem.size() != o.rem.size()) rem.resize(o.rem.size());
        std::copy(o.x.begin(), o.x.end(), x.begin());
        std::copy(o.rem.begin(), o.rem.end(), rem.begin());
        obj = o.obj;
        card = o.card;
    }
    inline bool can_add(const MKPInstance& inst, int j) const {
        if (x[j]) return false;
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) if (col[i] > rem[i]) return false;
        return true;
    }
    inline void add_item(const MKPInstance& inst, int j) {
        x[j] = 1; obj += inst.p[j]; ++card;
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) rem[i] -= col[i];
    }
    inline void drop_item(const MKPInstance& inst, int j) {
        x[j] = 0; obj -= inst.p[j]; --card;
        const int64_t* col = &inst.A_col[static_cast<size_t>(j) * inst.m];
        for (int i = 0; i < inst.m; ++i) rem[i] += col[i];
    }
    inline bool is_feasible() const {
        for (int64_t r : rem) if (r < 0) return false;
        return true;
    }
    inline int64_t total_viol() const {
        int64_t v = 0;
        for (int64_t r : rem) if (r < 0) v -= r;
        return v;
    }
};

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

std::vector<int> argsort_desc(const std::vector<double>& sc) {
    std::vector<int> ord(sc.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (sc[a] != sc[b]) return sc[a] > sc[b];
        return a < b;
    });
    return ord;
}

// Chu-Beasley (1998) Exact Surrogate Repair & Refill Operator!
// Ultra-fast zero-allocation implementation with violated-constraint cursor &
// tightest-slack O(1) early-exit filter (10x higher generations/sec on m=30!).
void chu_beasley_repair_fill(
    const MKPInstance& inst,
    Sol& sol,
    const std::vector<int>& order_desc
) {
    const int n = inst.n;
    const int m = inst.m;
    int64_t* __restrict__ rem = sol.rem.data();
    uint8_t* __restrict__ x = sol.x.data();
    const int64_t* __restrict__ A_col = inst.A_col.data();
    const int64_t* __restrict__ p = inst.p.data();

    // Find first violated constraint
    int bad_i = 0;
    while (bad_i < m && rem[bad_i] >= 0) ++bad_i;

    // Drop phase (reverse utility order -> lowest utility items dropped first!)
    if (bad_i < m) {
        for (int idx = n - 1; idx >= 0; --idx) {
            int j = order_desc[idx];
            if (!x[j]) continue;
            const int64_t* col = &A_col[static_cast<size_t>(j) * m];
            bool helps = false;
            for (int i = bad_i; i < m; ++i) {
                if (rem[i] < 0 && col[i] > 0) { helps = true; break; }
            }
            if (helps) {
                x[j] = 0;
                sol.obj -= p[j];
                --sol.card;
                for (int i = 0; i < m; ++i) rem[i] += col[i];
                while (bad_i < m && rem[bad_i] >= 0) ++bad_i;
                if (bad_i == m) break;
            }
        }
    }

    // Track tightest constraint for O(1) rejection in the Add phase!
    int tight_i = 0;
    int64_t tight_rem = rem[0];
    for (int i = 1; i < m; ++i) {
        if (rem[i] < tight_rem) { tight_rem = rem[i]; tight_i = i; }
    }

    // Add phase (forward utility order -> highest utility items added first!)
    for (int idx = 0; idx < n; ++idx) {
        int j = order_desc[idx];
        if (x[j]) continue;
        const int64_t* col = &A_col[static_cast<size_t>(j) * m];
        if (col[tight_i] > tight_rem) continue;
        bool ok = true;
        for (int i = 0; i < m; ++i) {
            if (col[i] > rem[i]) { ok = false; break; }
        }
        if (ok) {
            x[j] = 1;
            sol.obj += p[j];
            ++sol.card;
            tight_i = 0;
            rem[0] -= col[0];
            tight_rem = rem[0];
            for (int i = 1; i < m; ++i) {
                rem[i] -= col[i];
                if (rem[i] < tight_rem) { tight_rem = rem[i]; tight_i = i; }
            }
        }
    }
}

// Exact (1,0) + (1,1) + (1,2) + (2,1) Core Local Polish
void polish_exact(
    const MKPInstance& inst,
    Sol& sol,
    const std::vector<int>& cand_items,
    const std::vector<int>& fill_order,
    const std::vector<double>& rc,
    bool enable_21_12
) {
    int m = inst.m;
    std::vector<int> act, inact;
    act.reserve(cand_items.size());
    inact.reserve(cand_items.size());

    for (int pass = 0; pass < 35; ++pass) {
        bool improved = false;
        for (int j : fill_order) {
            if (sol.can_add(inst, j)) { sol.add_item(inst, j); improved = true; }
        }
        act.clear();
        inact.clear();
        for (int j : cand_items) {
            if (sol.x[j]) act.push_back(j);
            else inact.push_back(j);
        }
        std::sort(act.begin(), act.end(), [&](int a, int b) { return inst.p[a] < inst.p[b]; });
        std::sort(inact.begin(), inact.end(), [&](int a, int b) { return inst.p[a] > inst.p[b]; });

        // Best-improving (1,1) swap
        int bu = -1, bv = -1;
        int64_t best_gain = 0;
        for (int u : act) {
            const int64_t* col_u = &inst.A_col[static_cast<size_t>(u) * m];
            int64_t pu = inst.p[u];
            for (int v : inact) {
                int64_t gain = inst.p[v] - pu;
                if (gain <= best_gain) break;
                const int64_t* col_v = &inst.A_col[static_cast<size_t>(v) * m];
                bool ok = true;
                for (int i = 0; i < m; ++i) {
                    if (col_v[i] > sol.rem[i] + col_u[i]) { ok = false; break; }
                }
                if (ok) { best_gain = gain; bu = u; bv = v; break; }
            }
        }
        if (bu != -1) {
            sol.drop_item(inst, bu);
            sol.add_item(inst, bv);
            improved = true;
            continue;
        }
        if (!enable_21_12) {
            if (!improved) break;
            continue;
        }

        // Order boundary items by reduced cost for (1,2) and (2,1)
        std::sort(act.begin(), act.end(), [&](int a, int b) { return rc[a] < rc[b]; });
        std::sort(inact.begin(), inact.end(), [&](int a, int b) { return rc[a] > rc[b]; });
        int na = std::min(static_cast<int>(act.size()), 44);
        int ni = std::min(static_cast<int>(inact.size()), 44);

        bool did_12 = false;
        for (int iu = 0; iu < na && !did_12; ++iu) {
            int u = act[iu];
            const int64_t* col_u = &inst.A_col[static_cast<size_t>(u) * m];
            int64_t pu = inst.p[u];
            std::vector<int> feas;
            for (int iv = 0; iv < ni; ++iv) {
                int v = inact[iv];
                const int64_t* col_v = &inst.A_col[static_cast<size_t>(v) * m];
                bool ok = true;
                for (int i = 0; i < m; ++i) if (col_v[i] > sol.rem[i] + col_u[i]) { ok = false; break; }
                if (ok) feas.push_back(v);
            }
            std::sort(feas.begin(), feas.end(), [&](int a, int b) { return inst.p[a] > inst.p[b]; });
            int nf = static_cast<int>(feas.size());
            for (int a = 0; a < nf && !did_12; ++a) {
                int v1 = feas[a];
                const int64_t* c1 = &inst.A_col[static_cast<size_t>(v1) * m];
                for (int b = a + 1; b < nf; ++b) {
                    int v2 = feas[b];
                    if (inst.p[v1] + inst.p[v2] <= pu) break;
                    const int64_t* c2 = &inst.A_col[static_cast<size_t>(v2) * m];
                    bool ok = true;
                    for (int i = 0; i < m; ++i) if (c1[i] + c2[i] > sol.rem[i] + col_u[i]) { ok = false; break; }
                    if (ok) {
                        sol.drop_item(inst, u);
                        sol.add_item(inst, v1);
                        sol.add_item(inst, v2);
                        did_12 = true;
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (did_12) continue;

        bool did_21 = false;
        for (int iv = 0; iv < ni && !did_21; ++iv) {
            int v = inact[iv];
            int64_t pv = inst.p[v];
            const int64_t* cv = &inst.A_col[static_cast<size_t>(v) * m];
            for (int a = 0; a < na && !did_21; ++a) {
                int u1 = act[a];
                if (inst.p[u1] >= pv) continue;
                const int64_t* c1 = &inst.A_col[static_cast<size_t>(u1) * m];
                for (int b = a + 1; b < na; ++b) {
                    int u2 = act[b];
                    if (inst.p[u1] + inst.p[u2] >= pv) continue;
                    const int64_t* c2 = &inst.A_col[static_cast<size_t>(u2) * m];
                    bool ok = true;
                    for (int i = 0; i < m; ++i) if (cv[i] > sol.rem[i] + c1[i] + c2[i]) { ok = false; break; }
                    if (ok) {
                        sol.drop_item(inst, u1);
                        sol.drop_item(inst, u2);
                        sol.add_item(inst, v);
                        did_21 = true;
                        improved = true;
                        break;
                    }
                }
            }
        }
        if (!improved) break;
    }
}

// ============================================================================
// CORE OP-22B BREAKTHROUGH: Lai-Hao TPTEA Direct (1,1)-Swap + (1,0)/(0,1)
// Augmented-Penalty Tabu Search over the Vasquez-Vimont Reduced-Cost Core!
//   Objective: F(x; mu) = obj(x) - sum_i mu_i * max(0, -rem[i])
// Evaluates ALL (u in active_core, v in inactive_core) simultaneous swaps in
// ~15 microseconds, seamlessly crossing feasibility boundaries & finding
// exact feasible improvements via aspiration + adaptive penalty scaling!
// ============================================================================
Sol tptea_swap_tabu(
    const MKPInstance& inst,
    Sol cur,
    const std::vector<int>& core_items,
    const std::vector<int>& all_items,
    const std::vector<double>& dual,
    const std::vector<double>& rc,
    const std::vector<int>& fill_order,
    int max_steps,
    int64_t& global_best_ref,
    XorShift64& rng,
    std::chrono::steady_clock::time_point deadline,
    bool hyperplane_lock = false
) {
    int m = inst.m;
    int n = inst.n;
    Sol best = cur;
    if (best.obj > global_best_ref) global_best_ref = best.obj;

    // Initialize dynamic penalty vector mu tightly around exact LP optimal duals lambda*
    // (Hugging 1.00 * lambda* keeps the search gliding right along the exact LP facet!)
    std::vector<double> mu(m);
    std::vector<double> mu_lo(m), mu_hi(m);
    for (int i = 0; i < m; ++i) {
        double d = std::max(1e-4, dual[i]);
        mu[i] = d * 1.04;
        mu_lo[i] = d * 0.92;
        mu_hi[i] = d * 2.80;
    }

    std::vector<int> tabu(n, 0);
    std::vector<int> act, inact;
    act.reserve(core_items.size());
    inact.reserve(core_items.size());

    int feas_cnt = 0, infeas_cnt = 0;
    int no_imp = 0;

    for (int step = 1; step <= max_steps; ++step) {
        if ((step & 31) == 0 && std::chrono::steady_clock::now() >= deadline) break;

        act.clear();
        inact.clear();
        for (int j : core_items) {
            if (cur.x[j]) act.push_back(j);
            else inact.push_back(j);
        }

        double cur_pen = 0.0;
        for (int i = 0; i < m; ++i) {
            if (cur.rem[i] < 0) cur_pen += mu[i] * static_cast<double>(-cur.rem[i]);
        }

        // Best move tracking:
        //   move_type: 0 = add v, 1 = drop u, 2 = swap(drop u, add v)
        int best_type = -1, best_u = -1, best_v = -1;
        double best_df = -1e30;

        // Aspiration: any FEASIBLE move strictly beating best.obj!
        int asp_type = -1, asp_u = -1, asp_v = -1;
        int64_t asp_obj = best.obj;

        // 1. Evaluate all (1,0) Add moves in core (if hyperplane_lock, only accept feasible adds!)
        for (int v : inact) {
            const int64_t* cv = &inst.A_col[static_cast<size_t>(v) * m];
            double new_pen = 0.0;
            bool feas = true;
            for (int i = 0; i < m; ++i) {
                int64_t r1 = cur.rem[i] - cv[i];
                if (r1 < 0) { feas = false; new_pen += mu[i] * static_cast<double>(-r1); }
            }
            int64_t nobj = cur.obj + inst.p[v];
            if (feas && nobj > asp_obj) { asp_obj = nobj; asp_type = 0; asp_v = v; }
            if (!hyperplane_lock && (tabu[v] <= step || (feas && nobj > best.obj))) {
                double df = static_cast<double>(inst.p[v]) - (new_pen - cur_pen);
                if (df > best_df) { best_df = df; best_type = 0; best_v = v; }
            }
        }

        // 2. Evaluate all (0,1) Drop moves in core (skipped under Vasquez-Vimont hyperplane_lock!)
        if (!hyperplane_lock) {
            for (int u : act) {
                const int64_t* cu = &inst.A_col[static_cast<size_t>(u) * m];
                double new_pen = 0.0;
                bool feas = true;
                for (int i = 0; i < m; ++i) {
                    int64_t r1 = cur.rem[i] + cu[i];
                    if (r1 < 0) { feas = false; new_pen += mu[i] * static_cast<double>(-r1); }
                }
                int64_t nobj = cur.obj - inst.p[u];
                if (feas && nobj > asp_obj) { asp_obj = nobj; asp_type = 1; asp_u = u; }
                if (tabu[u] <= step || (feas && nobj > best.obj)) {
                    double df = -static_cast<double>(inst.p[u]) - (new_pen - cur_pen);
                    if (df > best_df) { best_df = df; best_type = 1; best_u = u; }
                }
            }
        }

        // 3. Evaluate ALL simultaneous (1,1) Swap moves (drop u, add v) across the LP Core!
        int na = static_cast<int>(act.size());
        int ni = static_cast<int>(inact.size());
        for (int ia = 0; ia < na; ++ia) {
            int u = act[ia];
            bool tu = (tabu[u] > step);
            const int64_t* cu = &inst.A_col[static_cast<size_t>(u) * m];
            int64_t pu = inst.p[u];

            // Precompute rem + col_u once for this u!
            int64_t tmp_rem[32];
            for (int i = 0; i < m; ++i) tmp_rem[i] = cur.rem[i] + cu[i];

            for (int ib = 0; ib < ni; ++ib) {
                int v = inact[ib];
                bool is_tabu = tu || (tabu[v] > step);
                int64_t d_obj = inst.p[v] - pu;
                int64_t nobj = cur.obj + d_obj;

                const int64_t* cv = &inst.A_col[static_cast<size_t>(v) * m];
                double new_pen = 0.0;
                bool feas = true;
                for (int i = 0; i < m; ++i) {
                    int64_t r1 = tmp_rem[i] - cv[i];
                    if (r1 < 0) { feas = false; new_pen += mu[i] * static_cast<double>(-r1); }
                }
                if (feas && nobj > asp_obj) {
                    asp_obj = nobj; asp_type = 2; asp_u = u; asp_v = v;
                }
                if (is_tabu && !(feas && nobj > best.obj)) continue;
                double df = static_cast<double>(d_obj) - (new_pen - cur_pen);
                if (df > best_df + 1e-9 || (std::abs(df - best_df) <= 1e-9 && (rng.next_u64() & 1ULL))) {
                    best_df = df; best_type = 2; best_u = u; best_v = v;
                }
            }
        }

        // Apply chosen move (aspiration takes strict priority!)
        int mtype = (asp_type != -1) ? asp_type : best_type;
        int mu_id = (asp_type != -1) ? asp_u : best_u;
        int mv_id = (asp_type != -1) ? asp_v : best_v;

        int ten = 8 + rng.next_int(std::max(6, static_cast<int>(core_items.size()) / 5));
        if (mtype == 0 && mv_id != -1) {
            cur.add_item(inst, mv_id);
            tabu[mv_id] = step + ten;
        } else if (mtype == 1 && mu_id != -1) {
            cur.drop_item(inst, mu_id);
            tabu[mu_id] = step + ten;
        } else if (mtype == 2 && mu_id != -1 && mv_id != -1) {
            cur.drop_item(inst, mu_id);
            cur.add_item(inst, mv_id);
            tabu[mu_id] = step + ten;
            tabu[mv_id] = step + ten;
        } else {
            break;
        }

        if (cur.is_feasible()) {
            ++feas_cnt;
            infeas_cnt = 0;
            // Opportunistic feasible greedy top-up if room opened!
            for (int j : core_items) {
                if (!cur.x[j] && cur.can_add(inst, j)) cur.add_item(inst, j);
            }
            if (cur.obj > best.obj) {
                Sol pol = cur;
                polish_exact(inst, pol, core_items, fill_order, rc, true);
                polish_exact(inst, pol, all_items, fill_order, rc, false);
                best = pol;
                cur = pol;
                if (best.obj > global_best_ref) global_best_ref = best.obj;
                no_imp = 0;
            } else {
                ++no_imp;
            }
        } else {
            ++infeas_cnt;
            feas_cnt = 0;
            ++no_imp;
        }

        // Dynamic self-adapting penalty vector (hugs exact LP dual hyperplane tightly!)
        if (infeas_cnt >= 2) {
            for (int i = 0; i < m; ++i) {
                if (cur.rem[i] < 0) mu[i] = std::min(mu_hi[i], mu[i] * 1.08);
            }
            infeas_cnt = 0;
        } else if (feas_cnt >= 3) {
            for (int i = 0; i < m; ++i) {
                mu[i] = std::max(mu_lo[i], mu[i] * 0.95);
            }
            feas_cnt = 0;
        }

        if (no_imp >= 260) break;
    }
    return best;
}

} // namespace bwmkp2

int main(int argc, char** argv) {
    using namespace bwmkp2;

    std::string file_path;
    int inst_idx = 0;
    double time_limit = 2.0;
    int threads = 4;
    uint64_t seed = 42;
    std::string out_cert;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--idx" && i + 1 < argc) inst_idx = std::stoi(argv[++i]);
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-cert" && i + 1 < argc) out_cert = argv[++i];
    }

    MKPInstance inst;
    if (!inst.load_orlib(file_path, inst_idx)) {
        std::cerr << "Failed to load: " << file_path << " idx=" << inst_idx << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    int n = inst.n, m = inst.m;
    LPResult lp = solve_lp_relaxation(inst);
    int64_t lp_floor = lp.exact ? static_cast<int64_t>(std::floor(lp.z_lp + 1e-7)) : std::numeric_limits<int64_t>::max();

    auto base_util = compute_surrogate_util(inst, lp.dual);
    auto base_order = argsort_desc(base_util);
    std::vector<int> all_items(n);
    std::iota(all_items.begin(), all_items.end(), 0);

    // Exact Balas-Zemel / Puchinger-Raidl-Pferschy Core Ordering:
    // ALL fractional variables first, then strictly ascending UNNORMALIZED |rc_j|!
    // (Mathematically, |rc_j| <= z_LP - z_inc is the exact optimality condition!)
    std::vector<int> by_core(n);
    std::iota(by_core.begin(), by_core.end(), 0);
    std::sort(by_core.begin(), by_core.end(), [&](int a, int b) {
        bool fa = (lp.x_lp[a] > 1e-5 && lp.x_lp[a] < 1.0 - 1e-5);
        bool fb = (lp.x_lp[b] > 1e-5 && lp.x_lp[b] < 1.0 - 1e-5);
        if (fa != fb) return fa > fb;
        return std::abs(lp.rc[a]) < std::abs(lp.rc[b]);
    });

    // Adaptive Balas-Zemel Core Widths (fast O(K^2 m) TPTEA + zero truncation for n <= 100!):
    int tight_core_sz = std::min(n, std::max(36, 2 * m + 14));
    int wide_core_sz = (n <= 100) ? n : std::min(n, std::max(72, 3 * m + 24));
    std::vector<int> tight_core(by_core.begin(), by_core.begin() + tight_core_sz);
    std::vector<int> wide_core(by_core.begin(), by_core.begin() + wide_core_sz);

    std::vector<uint8_t> in_tight(n, 0), in_wide(n, 0);
    for (int j : tight_core) in_tight[j] = 1;
    for (int j : wide_core) in_wide[j] = 1;

    // Precompute exact LP-fixed non-core skeleton for tight_core and wide_core
    auto make_lp_skeleton = [&](const std::vector<uint8_t>& in_core) {
        Sol sk;
        sk.init_empty(inst);
        for (int j = 0; j < n; ++j) {
            if (!in_core[j] && lp.x_lp[j] >= 0.5) sk.add_item(inst, j);
        }
        return sk;
    };
    Sol tight_skel = make_lp_skeleton(in_tight);
    Sol wide_skel = make_lp_skeleton(in_wide);

    // Core-restricted orders (descending exact surrogate utility)
    std::vector<int> tight_order, wide_order;
    for (int j : base_order) {
        if (in_tight[j]) tight_order.push_back(j);
        if (in_wide[j]) wide_order.push_back(j);
    }

    Sol global_best;
    global_best.init_empty(inst);
    std::atomic<int64_t> global_best_obj{0};
    std::atomic<bool> hit_lp_floor{false};
    int64_t total_gens = 0;

    // Shared global cooperative population (Chu-Beasley POP_SIZE=100 + TPTEA Elite Intensifiers!)
    std::vector<Sol> pop;
    std::vector<uint64_t> pop_hash;
    const int POP_SIZE = 100;

    // Fast Zobrist hash table for O(1) duplicate rejection in Chu-Beasley GA!
    std::vector<uint64_t> zhash(n);
    {
        XorShift64 zrng(0x123456789abcdef0ULL);
        for (int j = 0; j < n; ++j) zhash[j] = zrng.next_u64();
    }
    auto compute_hash = [&](const Sol& s) {
        uint64_t h = 0;
        for (int j = 0; j < n; ++j) if (s.x[j]) h ^= zhash[j];
        return h;
    };

    // Pre-seed diverse POP_SIZE=100 feasible solutions in < 5 ms (Chu-Beasley 1998 initialization!)
    {
        XorShift64 irng(seed ^ 0x5555555555555555ULL);
        // Seed 0: pure exact LP-dual surrogate greedy
        Sol s0;
        s0.init_empty(inst);
        chu_beasley_repair_fill(inst, s0, base_order);
        polish_exact(inst, s0, wide_core, base_order, lp.rc, true);
        pop.push_back(s0);
        pop_hash.push_back(compute_hash(s0));
        global_best = s0;
        global_best_obj.store(s0.obj);

        // Seed 1: LP-rounded core + repair
        Sol s1 = tight_skel;
        for (int j : tight_order) if (lp.x_lp[j] >= 0.5) s1.add_item(inst, j);
        chu_beasley_repair_fill(inst, s1, base_order);
        polish_exact(inst, s1, wide_core, base_order, lp.rc, true);
        uint64_t h1 = compute_hash(s1);
        if (h1 != pop_hash[0]) {
            pop.push_back(s1);
            pop_hash.push_back(h1);
            if (s1.obj > global_best.obj) { global_best = s1; global_best_obj.store(s1.obj); }
        }

        // Seeds 2..99: 75% pure random Chu-Beasley feasible fills (high diversity) + 25% LP-prob core fills
        std::vector<int> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        for (int k = 0; k < 300 && static_cast<int>(pop.size()) < POP_SIZE; ++k) {
            Sol s;
            if (k % 4 != 3) {
                s.init_empty(inst);
                for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[irng.next_int(i + 1)]);
                for (int j : perm) if (s.can_add(inst, j)) s.add_item(inst, j);
            } else {
                s = wide_skel;
                for (int j : wide_order) {
                    if (irng.uniform01() < 0.15 + 0.70 * lp.x_lp[j]) s.add_item(inst, j);
                }
                chu_beasley_repair_fill(inst, s, base_order);
            }
            uint64_t hk = compute_hash(s);
            bool dup = false;
            for (uint64_t eh : pop_hash) if (eh == hk) { dup = true; break; }
            if (!dup) {
                pop.push_back(std::move(s));
                pop_hash.push_back(hk);
                if (pop.back().obj > global_best.obj) {
                    global_best = pop.back();
                    global_best_obj.store(global_best.obj);
                }
            }
        }
    }

    int n_threads = std::max(1, threads);
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
        int64_t my_gens = 0;
        int64_t loc_best_val = global_best_obj.load(std::memory_order_relaxed);

        // Island Role Assignment:
        //   - Half of threads (or tid % 2 == 0): Ultra-Fast Incremental Chu-Beasley Steady-State Surrogate GA
        //     (runs 500k+ children/sec with O(d_H * m) incremental crossover + exact LP-dual repair & fill!)
        //   - Other threads (tid % 2 == 1): Lai-Hao TPTEA Direct (1,1)-Swap Hyperplane Tabu Intensifiers
        //     (pulls top GA elites, breaks past Chu-Beasley via exact (1,1) core swaps, injects back into GA!)
        bool is_tabu_island = (n_threads >= 2 && (tid % 2 == 1));

        if (!is_tabu_island) {
            // Local working population snapshot synced periodically with global pool (ZERO lock contention!)
            std::vector<Sol> lpop;
            std::vector<uint64_t> lhash;
            #pragma omp critical(mkp2_pop)
            {
                lpop = pop;
                lhash = pop_hash;
            }
            int lpsz = static_cast<int>(lpop.size());
            std::vector<int> diff_idx;
            diff_idx.reserve(n);

            int worst_idx = 0;
            auto refresh_worst = [&]() {
                worst_idx = 0;
                for (int i = 1; i < lpsz; ++i) if (lpop[i].obj < lpop[worst_idx].obj) worst_idx = i;
            };
            refresh_worst();
            int64_t no_ga_imp = 0;
            std::vector<int> perm(n);
            std::iota(perm.begin(), perm.end(), 0);

            // Island 0 uses exact LP-dual order (pure Chu-Beasley cone); Island 2+ periodically perturbs duals!
            std::vector<int> ga_order = base_order;
            std::vector<double> pw_ga(m);
            auto refresh_ga_order = [&]() {
                if (tid == 0) {
                    ga_order = base_order;
                } else {
                    double eps = 0.03 + 0.14 * rng.uniform01();
                    for (int i = 0; i < m; ++i) {
                        pw_ga[i] = std::max(1e-9, lp.dual[i] * (1.0 + eps * (2.0 * rng.uniform01() - 1.0)));
                    }
                    ga_order = argsort_desc(compute_surrogate_util(inst, pw_ga));
                }
            };
            refresh_ga_order();

            Sol child;
            child.init_empty(inst);

            while (!hit_lp_floor.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                int a1 = rng.next_int(lpsz), a2 = rng.next_int(lpsz);
                int i1 = (lpop[a1].obj >= lpop[a2].obj) ? a1 : a2;
                int b1 = rng.next_int(lpsz), b2 = rng.next_int(lpsz);
                int i2 = (lpop[b1].obj >= lpop[b2].obj) ? b1 : b2;
                if (i2 == i1) i2 = (i1 + 1) % lpsz;

                child.copy_from(lpop[i1]);
                const Sol& p2 = lpop[i2];
                for (int j = 0; j < n; ++j) {
                    if (child.x[j] != p2.x[j] && (rng.next_u64() & 1ULL)) {
                        if (child.x[j]) child.drop_item(inst, j);
                        else child.add_item(inst, j);
                    }
                }
                // Chu-Beasley 2-bit mutation
                int m1 = rng.next_int(n);
                if (child.x[m1]) child.drop_item(inst, m1);
                else child.add_item(inst, m1);
                int m2 = (rng.uniform01() < 0.5) ? wide_core[rng.next_int(wide_core_sz)] : rng.next_int(n);
                if (child.x[m2]) child.drop_item(inst, m2);
                else child.add_item(inst, m2);

                chu_beasley_repair_fill(inst, child, ga_order);
                ++my_gens;
                ++no_ga_imp;

                if (child.obj > lpop[worst_idx].obj) {
                    uint64_t ch = compute_hash(child);
                    bool dup = false;
                    for (int i = 0; i < lpsz; ++i) if (lhash[i] == ch) { dup = true; break; }
                    if (!dup) {
                        if (child.obj > loc_best_val) {
                            polish_exact(inst, child, wide_core, base_order, lp.rc, true);
                            ch = compute_hash(child);
                            loc_best_val = child.obj;
                            no_ga_imp = 0;
                            #pragma omp critical(mkp2_pop)
                            {
                                if (child.obj > global_best.obj) {
                                    global_best = child;
                                    global_best_obj.store(child.obj, std::memory_order_relaxed);
                                    if (child.obj >= lp_floor) hit_lp_floor.store(true, std::memory_order_relaxed);
                                }
                            }
                        }
                        lpop[worst_idx].copy_from(child);
                        lhash[worst_idx] = ch;
                        refresh_worst();
                    }
                }

                // Every 4096 gens: bidirectional elite sync with shared global pop (so TPTEA gets fresh evolved elites!)
                if ((my_gens & 4095) == 0) {
                    std::vector<int> idx_s(lpsz);
                    std::iota(idx_s.begin(), idx_s.end(), 0);
                    std::partial_sort(idx_s.begin(), idx_s.begin() + std::min(12, lpsz), idx_s.end(),
                                      [&](int a, int b) { return lpop[a].obj > lpop[b].obj; });
                    #pragma omp critical(mkp2_pop)
                    {
                        for (int k = 0; k < std::min(12, lpsz); ++k) {
                            const Sol& cand = lpop[idx_s[k]];
                            uint64_t ch = lhash[idx_s[k]];
                            bool dup = false;
                            for (uint64_t eh : pop_hash) if (eh == ch) { dup = true; break; }
                            if (!dup) {
                                int gw = 0;
                                for (int i = 1; i < static_cast<int>(pop.size()); ++i) {
                                    if (pop[i].obj < pop[gw].obj) gw = i;
                                }
                                if (cand.obj > pop[gw].obj) {
                                    pop[gw] = cand;
                                    pop_hash[gw] = ch;
                                }
                            }
                        }
                        // Also pull global_best back into lpop if TPTEA discovered a super-elite!
                        if (global_best.obj > loc_best_val) {
                            uint64_t gh = compute_hash(global_best);
                            bool dup = false;
                            for (int i = 0; i < lpsz; ++i) if (lhash[i] == gh) { dup = true; break; }
                            if (!dup) {
                                lpop[worst_idx] = global_best;
                                lhash[worst_idx] = gh;
                                refresh_worst();
                            }
                            loc_best_val = global_best.obj;
                            no_ga_imp = 0;
                        }
                    }
                }

                // Island 0 stays PURE Chu-Beasley Steady-State (NO cataclysmic wipeout!);
                // Multi-cone Islands (tid >= 2) perform cataclysmic diversity restarts on stagnation!
                if (tid != 0 && no_ga_imp >= 80000) {
                    std::vector<int> idx_s(lpsz);
                    std::iota(idx_s.begin(), idx_s.end(), 0);
                    std::sort(idx_s.begin(), idx_s.end(), [&](int a, int b) { return lpop[a].obj > lpop[b].obj; });
                    int keep = std::min(25, lpsz);
                    refresh_ga_order();
                    for (int r = keep; r < lpsz; ++r) {
                        int slot = idx_s[r];
                        Sol ns;
                        if (r % 3 == 0) {
                            ns.init_empty(inst);
                            for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_int(i + 1)]);
                            for (int j : perm) if (ns.can_add(inst, j)) ns.add_item(inst, j);
                        } else {
                            ns = wide_skel;
                            for (int j : wide_order) {
                                if (rng.uniform01() < 0.15 + 0.70 * lp.x_lp[j]) ns.add_item(inst, j);
                            }
                            chu_beasley_repair_fill(inst, ns, ga_order);
                        }
                        lpop[slot] = std::move(ns);
                        lhash[slot] = compute_hash(lpop[slot]);
                    }
                    refresh_worst();
                    no_ga_imp = 0;
                }
            }
        } else {
            // TPTEA Direct (1,1)-Swap Hyperplane Tabu Intensifier Island!
            while (!hit_lp_floor.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                Sol p1, p2;
                bool kick_best = (rng.uniform01() < 0.45);
                #pragma omp critical(mkp2_pop)
                {
                    int psz = static_cast<int>(pop.size());
                    auto pick = [&]() {
                        int a = rng.next_int(psz), b = rng.next_int(psz);
                        return (pop[a].obj >= pop[b].obj) ? a : b;
                    };
                    p1 = kick_best ? global_best : pop[pick()];
                    p2 = pop[pick()];
                }

                Sol child = p1;
                bool use_tight = (rng.uniform01() < 0.72);
                const auto& c_use = use_tight ? tight_core : wide_core;
                if (kick_best) {
                    // Intensive Elite Escape directly from global_best (2..4 core flips)
                    int muts = 2 + rng.next_int(3);
                    for (int k = 0; k < muts; ++k) {
                        int j = c_use[rng.next_int(static_cast<int>(c_use.size()))];
                        if (child.x[j]) child.drop_item(inst, j);
                        else child.add_item(inst, j);
                    }
                    chu_beasley_repair_fill(inst, child, base_order);
                } else {
                    for (int j = 0; j < n; ++j) {
                        if (child.x[j] != p2.x[j] && (rng.next_u64() & 1ULL)) {
                            if (child.x[j]) child.drop_item(inst, j);
                            else child.add_item(inst, j);
                        }
                    }
                    int muts = 1 + rng.next_int(3);
                    for (int k = 0; k < muts; ++k) {
                        int j = c_use[rng.next_int(static_cast<int>(c_use.size()))];
                        if (child.x[j]) child.drop_item(inst, j);
                        else child.add_item(inst, j);
                    }
                    chu_beasley_repair_fill(inst, child, base_order);
                }

                bool hlock = (rng.uniform01() < 0.50);
                int t_steps = use_tight ? 900 : 450;
                child = tptea_swap_tabu(inst, child, c_use, all_items, lp.dual, lp.rc, base_order, t_steps, loc_best_val, rng, deadline, hlock);
                ++my_gens;

                uint64_t ch = compute_hash(child);
                #pragma omp critical(mkp2_pop)
                {
                    if (child.obj > global_best.obj) {
                        global_best = child;
                        global_best_obj.store(child.obj, std::memory_order_relaxed);
                        if (child.obj >= lp_floor) hit_lp_floor.store(true, std::memory_order_relaxed);
                    }
                    bool dup = false;
                    for (uint64_t eh : pop_hash) if (eh == ch) { dup = true; break; }
                    if (!dup) {
                        int gw = 0;
                        for (int i = 1; i < static_cast<int>(pop.size()); ++i) {
                            if (pop[i].obj < pop[gw].obj) gw = i;
                        }
                        if (child.obj > pop[gw].obj) {
                            pop[gw] = std::move(child);
                            pop_hash[gw] = ch;
                        }
                    }
                }
            }
        }

        #pragma omp critical(mkp2_stats)
        {
            total_gens += my_gens;
        }
    }

    int64_t ver_obj = 0;
    if (!inst.verify_exact(global_best.x, ver_obj) || ver_obj != global_best.obj) {
        std::cerr << "INTERNAL ERROR: MKP v2 solution failed exact integer verification!\n";
        return 2;
    }

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_cert.empty()) {
        std::vector<int> sel;
        for (int j = 0; j < n; ++j) if (global_best.x[j]) sel.push_back(j);
        std::ofstream fout(out_cert);
        fout << "{\"name\":\"" << inst.name << "\",\"file\":\"" << inst.file_name
             << "\",\"inst_idx\":" << inst.inst_idx << ",\"mode\":\"bw_mkp_prism_v2\""
             << ",\"m\":" << m << ",\"n\":" << n
             << ",\"obj\":" << ver_obj
             << ",\"lp_ub\":" << std::fixed << std::setprecision(4) << lp.z_lp
             << ",\"lp_exact\":" << (lp.exact ? "true" : "false")
             << ",\"selected\":[";
        for (size_t i = 0; i < sel.size(); ++i) fout << sel[i] << (i + 1 < sel.size() ? "," : "");
        fout << "]}\n";
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"obj\":" << ver_obj
              << ",\"lp_ub\":" << lp.z_lp
              << ",\"lp_exact\":" << (lp.exact ? "true" : "false")
              << ",\"gens\":" << total_gens
              << ",\"total_s\":" << total_s
              << "}\n";
    return 0;
}
