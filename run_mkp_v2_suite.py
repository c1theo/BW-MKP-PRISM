#!/usr/bin/env python3
"""
Runner for BW-MKP-PRISM v2 (Cooperative Chu-Beasley Steady-State Surrogate GA +
Lai-Hao TPTEA Direct (1,1)-Swap Hyperplane Tabu + Exact Balas-Zemel |rc_j| Core)
across ALL 270 Official OR-Library Chu-Beasley MKP Benchmarks (mknapcb1..mknapcb9).
Every emitted .mkp.json certificate is independently verified via verify_mkp.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from verify_mkp import MKPInstance, parse_orlib_file, verify_mkp_solution


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REGISTRY_PATH = DATA_DIR / "mkp_registry.json"
RESULTS_DIR = ROOT / "results"


def default_exe() -> Path:
    return ROOT / ("bw_mkp_prism_v2.exe" if platform.system().lower().startswith("win") else "bw_mkp_prism_v2")


def run_one_v2(
    exe: Path,
    meta: Dict,
    inst: MKPInstance,
    time_limit: float,
    threads: int,
    seed: int,
    cert_path: Path,
) -> Dict:
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(exe),
        "--file", str(DATA_DIR / meta["file"]),
        "--idx", str(meta["inst_idx"]),
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-cert", str(cert_path),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"bw_mkp_prism_v2 failed on {meta['name']}: {proc.stderr}\n{proc.stdout}")

    line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    res = json.loads(line)
    cdata = json.loads(cert_path.read_text(encoding="utf-8"))
    ver = verify_mkp_solution(inst, cdata["selected"], claimed_obj=int(res["obj"]))
    if not ver["valid"]:
        raise RuntimeError(f"VERIFICATION FAILED on {meta['name']}: {ver['errors']}")

    obj = int(ver["verified_obj"])
    lp_ub = float(meta["lp_ub"])
    cb97 = int(meta["cb97_ref"])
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
        "mode": "bw_mkp_prism_v2",
        "time_limit": float(time_limit),
        "threads": int(threads),
        "seed": int(seed),
        "obj": obj,
        "selected_count": int(ver["selected_count"]),
        "gap_lp_pct": round(100.0 * (lp_ub - obj) / max(1.0, lp_ub), 5),
        "delta_cb97": obj - cb97,
        "gens": int(res.get("gens", 0)),
        "elapsed": float(res.get("total_s", wall_s)),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="all")
    ap.add_argument("--time", type=float, default=4.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exe", default=str(default_exe()))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    if args.files == "all":
        selected = list(reg.values())
    else:
        allowed = {int(x.strip()) for x in args.files.split(",") if x.strip()}
        selected = [m for m in reg.values() if int(m["file_idx"]) in allowed]

    inst_map: Dict[str, MKPInstance] = {}
    for fname in sorted({m["file"] for m in selected}):
        for inst in parse_orlib_file(DATA_DIR / fname):
            inst_map[inst.name] = inst

    exe = Path(args.exe)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    certs_v2_dir = RESULTS_DIR / "certs_v2"
    certs_v2_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[mkp-v2] files={args.files} n_inst={len(selected)} time={args.time}s "
        f"threads={args.threads} workers={args.workers}",
        flush=True,
    )
    t0 = time.perf_counter()
    rows: List[Dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_one_v2, exe, m, inst_map[m["name"]], args.time, args.threads, args.seed, certs_v2_dir / f"{m['name']}.mkp.json")
            for m in selected
        ]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 30 == 0 or done == len(selected):
                print(f"  [mkp-v2] {done}/{len(selected)} verified ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: (r["file_idx"], r["inst_idx"]))
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[mkp-v2] Saved {len(rows)} rows to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
