#!/usr/bin/env python3
"""
Controlled Benchmark Runner for BW-MKP-PRISM across ALL 270 Official OR-Library
Chu-Beasley Multi-Dimensional Knapsack Problem (MKP) Benchmarks (mknapcb1..mknapcb9).

Phases:
  - ablation: Controlled equal-time 4-arm ablation (greedy_utility, surrogate_greedy,
              tabu_nocore, bw_mkp_prism), 100% pure C++20, identical wall-clock budget.
  - deep:     Deep multi-thread push (surrogate_greedy vs bw_mkp_prism), persisting
              ALL verified .mkp.json certificates in results/certs/.

Every single run is independently verified by verify_mkp.py (exact Python arbitrary-
precision integer A x <= b across all m dimensions, x in {0,1}^n, 0 drift).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

from verify_mkp import MKPInstance, parse_orlib_file, verify_mkp_solution


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REGISTRY_PATH = DATA_DIR / "mkp_registry.json"
RESULTS_DIR = ROOT / "results"


def default_exe() -> Path:
    return ROOT / ("bw_mkp_prism.exe" if platform.system().lower().startswith("win") else "bw_mkp_prism")


def load_all_instances(file_set: set[str]) -> Dict[str, MKPInstance]:
    out: Dict[str, MKPInstance] = {}
    for fname in sorted(file_set):
        for inst in parse_orlib_file(DATA_DIR / fname):
            out[inst.name] = inst
    return out


def run_one(
    exe: Path,
    meta: Dict,
    inst: MKPInstance,
    mode: str,
    time_limit: float,
    threads: int,
    seed: int,
    cert_path: Optional[Path],
) -> Dict:
    cleanup_tmp = False
    if cert_path is None:
        fd, tmp_name = tempfile.mkstemp(prefix=f"mkp_{meta['name']}_{mode}_", suffix=".json")
        os.close(fd)
        cert_path = Path(tmp_name)
        cleanup_tmp = True
    else:
        cert_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--file", str(DATA_DIR / meta["file"]),
        "--idx", str(meta["inst_idx"]),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-cert", str(cert_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"bw_mkp_prism failed on {meta['name']} mode={mode} rc={proc.returncode}:\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )

    line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    res = json.loads(line)

    cdata = json.loads(cert_path.read_text(encoding="utf-8"))
    ver = verify_mkp_solution(inst, cdata["selected"], claimed_obj=int(res["obj"]))
    if not ver["valid"]:
        raise RuntimeError(f"VERIFICATION FAILED on {meta['name']} mode={mode}: {ver['errors']}")

    if cleanup_tmp:
        try:
            cert_path.unlink(missing_ok=True)
        except OSError:
            pass

    obj = int(ver["verified_obj"])
    lp_ub = float(meta["lp_ub"])
    cb97 = int(meta["cb97_ref"])
    gap_lp_pct = 100.0 * (lp_ub - obj) / max(1.0, lp_ub)
    delta_cb97 = obj - cb97

    return {
        "name": meta["name"],
        "file": meta["file"],
        "file_idx": int(meta["file_idx"]),
        "inst_idx": int(meta["inst_idx"]),
        "family": meta["family"],
        "m": int(meta["m"]),
        "n": int(meta["n"]),
        "alpha": float(meta["alpha"]),
        "cb97_ref": cb97,
        "lp_ub": lp_ub,
        "cpp_lp_ub": float(res.get("lp_ub", 0.0)),
        "cpp_lp_exact": bool(res.get("lp_exact", False)),
        "lp_pivots": int(res.get("lp_pivots", 0)),
        "mode": mode,
        "time_limit": float(time_limit),
        "threads": int(threads),
        "seed": int(seed),
        "obj": obj,
        "selected_count": int(ver["selected_count"]),
        "gap_lp_pct": round(gap_lp_pct, 5),
        "delta_cb97": delta_cb97,
        "iters": int(res.get("iters", 0)),
        "pr_calls": int(res.get("pr_calls", 0)),
        "elapsed": float(res.get("total_s", wall_s)),
        "verified": True,
    }


def select_instances(reg: Dict[str, Dict], files_arg: str) -> List[Dict]:
    if files_arg == "all":
        return list(reg.values())
    allowed = {int(x.strip()) for x in files_arg.split(",") if x.strip()}
    return [m for m in reg.values() if int(m["file_idx"]) in allowed]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["ablation", "deep", "kernel_mip"])
    ap.add_argument("--files", default="all", help="Comma-separated file indices 1..9 or 'all'")
    ap.add_argument("--time", type=float, default=0.6)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--core-k", type=int, default=90)
    ap.add_argument("--mip-time", type=float, default=0.8)
    ap.add_argument("--deep-in", default="")
    ap.add_argument("--exe", default=str(default_exe()))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    selected = select_instances(reg, args.files)
    inst_map = load_all_instances({m["file"] for m in selected})
    exe = Path(args.exe)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[mkp-suite] phase={args.phase} files={args.files} n_inst={len(selected)} "
        f"time={args.time}s threads={args.threads} workers={args.workers}",
        flush=True,
    )
    t_start = time.perf_counter()

    if args.phase == "kernel_mip":
        import numpy as np
        from scipy.optimize import linprog
        from ortools.sat.python import cp_model

        deep_rows = json.loads(Path(args.deep_in).read_text(encoding="utf-8"))
        pure_by_name = {r["name"]: r for r in deep_rows if r["mode"] == "bw_mkp_prism"}
        certs_pure_dir = RESULTS_DIR / "certs_pure"
        certs_dir = RESULTS_DIR / "certs"
        certs_dir.mkdir(parents=True, exist_ok=True)

        def polish_one_mip(meta: Dict) -> Dict:
            name = meta["name"]
            inst = inst_map[name]
            r_pure = pure_by_name[name]
            pure_cert = json.loads((certs_pure_dir / f"{name}.mkp.json").read_text(encoding="utf-8"))
            pure_obj = int(r_pure["obj"])
            n, m = inst.n, inst.m

            # Exact continuous LP via HiGHS linprog to get exact reduced costs & fractional core
            c = -np.array(inst.profits, dtype=np.float64)
            A_ub = np.array(inst.weights, dtype=np.float64)
            b_ub = np.array(inst.capacities, dtype=np.float64)
            lp_res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
            x_lp = lp_res.x
            dual = np.maximum(0.0, -lp_res.ineqlin.marginals)
            rc = np.array(inst.profits, dtype=np.float64) - dual @ A_ub

            # True Angelelli-Mansini-Speranza LP-Diff Kernel Search:
            # Unfix ALL fractional LP variables + ALL pure_sel ^ lp_round items + smallest |rc_j|/p_j items
            pure_sel = set(int(j) for j in pure_cert["selected"])
            lp_round = {j for j in range(n) if x_lp[j] > 0.5}
            diff_set = pure_sel ^ lp_round

            k_core = min(n, max(args.core_k, len(diff_set) + 2 * m + 35))
            is_frac = (x_lp > 1e-5) & (x_lp < 1.0 - 1e-5)
            score = np.abs(rc) / np.maximum(1.0, np.array(inst.profits, dtype=np.float64))
            for j in range(n):
                if is_frac[j]:
                    score[j] = -2.0
                elif j in diff_set:
                    score[j] = -1.0
            core_idx = sorted(np.argsort(score)[:k_core].tolist())
            core_set = set(core_idx)

            fixed_sel = [j for j in range(n) if j not in core_set and j in pure_sel]
            rem_b = [inst.capacities[i] - sum(inst.weights[i][j] for j in fixed_sel) for i in range(m)]

            # Warm-started exact OR-Tools CP-SAT over the K-item reduced-cost kernel (strictly blind to BKS!)
            mdl = cp_model.CpModel()
            xs = [mdl.NewBoolVar(f"x_{k}") for k in range(len(core_idx))]
            for k, j in enumerate(core_idx):
                mdl.AddHint(xs[k], 1 if j in pure_sel else 0)
            for i in range(m):
                mdl.Add(sum(inst.weights[i][j] * xs[k] for k, j in enumerate(core_idx)) <= rem_b[i])
            mdl.Maximize(sum(inst.profits[j] * xs[k] for k, j in enumerate(core_idx)))

            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = float(args.mip_time)
            solver.parameters.num_search_workers = 4
            solver.parameters.random_seed = 42

            t0_m = time.perf_counter()
            st = solver.Solve(mdl)
            dt_m = time.perf_counter() - t0_m

            hybrid_obj = pure_obj
            improved = False
            proved_full_opt = False
            status_str = solver.StatusName(st)

            # Mirror pure cert first so certs/ always stays clean
            (certs_dir / f"{name}.mkp.json").write_text(json.dumps(pure_cert), encoding="utf-8")

            if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                take_core = [core_idx[k] for k in range(len(core_idx)) if solver.Value(xs[k]) == 1]
                cand_sel = sorted(fixed_sel + take_core)
                ver = verify_mkp_solution(inst, cand_sel)
                if ver["valid"] and int(ver["verified_obj"]) > pure_obj:
                    hybrid_obj = int(ver["verified_obj"])
                    improved = True
                    new_cert = dict(pure_cert)
                    new_cert["mode"] = "bw_mkp_prism_core_cpsat"
                    new_cert["obj"] = hybrid_obj
                    new_cert["selected"] = cand_sel
                    (certs_dir / f"{name}.mkp.json").write_text(json.dumps(new_cert), encoding="utf-8")
                if k_core == n and st == cp_model.OPTIMAL:
                    proved_full_opt = True

            lp_ub = float(meta["lp_ub"])
            cb97 = int(meta["cb97_ref"])
            return {
                "name": name,
                "family": meta["family"],
                "m": m,
                "n": n,
                "alpha": float(meta["alpha"]),
                "cb97_ref": cb97,
                "lp_ub": lp_ub,
                "pure_cpp_obj": pure_obj,
                "hybrid_obj": hybrid_obj,
                "pure_gap_lp_pct": round(100.0 * (lp_ub - pure_obj) / max(1.0, lp_ub), 5),
                "hybrid_gap_lp_pct": round(100.0 * (lp_ub - hybrid_obj) / max(1.0, lp_ub), 5),
                "pure_delta_cb97": pure_obj - cb97,
                "hybrid_delta_cb97": hybrid_obj - cb97,
                "core_k": k_core,
                "mip_improved": improved,
                "proved_full_opt": proved_full_opt,
                "mip_s": round(dt_m, 4),
                "mip_status": status_str,
            }

        krows: List[Dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(polish_one_mip, m) for m in selected]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                krows.append(fut.result())
                done += 1
                if done % 30 == 0 or done == len(selected):
                    print(f"  [kernel_mip] {done}/{len(selected)} verified ({time.perf_counter()-t_start:.1f}s)", flush=True)
        krows.sort(key=lambda r: (r["m"], r["n"], r["name"]))
        out_path.write_text(json.dumps(krows, indent=2), encoding="utf-8")
        print(f"[kernel_mip] Saved {len(krows)} rows to {out_path} in {time.perf_counter()-t_start:.1f}s", flush=True)
        return

    if args.phase == "ablation":
        modes = ["greedy_utility", "surrogate_greedy", "tabu_nocore", "bw_mkp_prism"]
        tasks = [(m, mode, None) for m in selected for mode in modes]
    else:
        modes = ["surrogate_greedy", "bw_mkp_prism"]
        certs_pure_dir = RESULTS_DIR / "certs_pure"
        certs_dir = RESULTS_DIR / "certs"
        certs_pure_dir.mkdir(parents=True, exist_ok=True)
        certs_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        for m in selected:
            tasks.append((m, "surrogate_greedy", None))
            tasks.append((m, "bw_mkp_prism", certs_pure_dir / f"{m['name']}.mkp.json"))

    rows: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_one, exe, m, inst_map[m["name"]], mode, args.time, args.threads, args.seed, cp)
            for (m, mode, cp) in tasks
        ]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            if args.phase == "deep" and r["mode"] == "bw_mkp_prism":
                src = RESULTS_DIR / "certs_pure" / f"{r['name']}.mkp.json"
                dst = RESULTS_DIR / "certs" / f"{r['name']}.mkp.json"
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            done += 1
            if done % 40 == 0 or done == len(tasks):
                print(f"  [{args.phase}] {done}/{len(tasks)} verified ({time.perf_counter()-t_start:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["file_idx"], r["inst_idx"], modes.index(r["mode"])))
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[{args.phase}] Saved {len(rows)} rows to {out_path} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
