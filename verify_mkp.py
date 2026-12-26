#!/usr/bin/env python3
"""
Independent Zero-Tolerance Exact Integer Verifier & Official Parser for the
270 OR-Library Chu-Beasley Multi-Dimensional Knapsack Problem (MKP) Benchmarks
(mknapcb1.txt .. mknapcb9.txt: m in {5, 10, 30}, n in {100, 250, 500},
 tightness alpha in {0.25, 0.50, 0.75}, plus official mkcbres.txt reference table).

Exact Integer Verification Rules:
  1. Solution vector x has length n with every entry strictly in {0, 1}.
  2. For every dimension i in 0..m-1: sum_{j=0}^{n-1} A[i][j] * x[j] <= b[i]
     using exact Python arbitrary-precision integers (0 tolerance!).
  3. Exact objective profit: sum_{j=0}^{n-1} p[j] * x[j] == claimed_obj (0 drift!).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class MKPInstance:
    name: str
    file_name: str
    inst_idx: int  # 0..29 within mknapcb{k}.txt
    m: int
    n: int
    alpha: float
    profits: List[int]
    weights: List[List[int]]  # m x n
    capacities: List[int]     # m


def parse_orlib_file(path: Path) -> List[MKPInstance]:
    tokens = path.read_text(encoding="utf-8").split()
    pos = 0
    k_count = int(tokens[pos]); pos += 1
    out: List[MKPInstance] = []
    for idx in range(k_count):
        n = int(tokens[pos]); pos += 1
        m = int(tokens[pos]); pos += 1
        _opt_placeholder = float(tokens[pos]); pos += 1
        profits = [int(tokens[pos + j]) for j in range(n)]
        pos += n
        weights: List[List[int]] = []
        for _ in range(m):
            row = [int(tokens[pos + j]) for j in range(n)]
            pos += n
            weights.append(row)
        capacities = [int(tokens[pos + i]) for i in range(m)]
        pos += m

        alpha = [0.25, 0.50, 0.75][idx // 10]
        name = f"{m}.{n}-{idx:02d}"
        out.append(MKPInstance(
            name=name,
            file_name=path.name,
            inst_idx=idx,
            m=m,
            n=n,
            alpha=alpha,
            profits=profits,
            weights=weights,
            capacities=capacities,
        ))
    assert pos == len(tokens), f"Trailing tokens in {path.name}: {pos} vs {len(tokens)}"
    return out


def parse_mkcbres(path: Path) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Parse official OR-Library mkcbres.txt -> (cb97_ga_best, lp_relaxation)."""
    text = path.read_text(encoding="utf-8")
    pat = re.compile(r"^\s*(\d+\.\d+-\d+)\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)\s*$")
    cb_ga: Dict[str, int] = {}
    lp_ub: Dict[str, float] = {}
    seen_first = set()
    for ln in text.splitlines():
        m = pat.match(ln)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        if name not in seen_first:
            seen_first.add(name)
            cb_ga[name] = int(round(float(val_s)))
        else:
            lp_ub[name] = float(val_s)
    return cb_ga, lp_ub


def verify_mkp_solution(
    inst: MKPInstance,
    selected_indices: List[int],
    claimed_obj: Optional[int] = None,
) -> Dict[str, object]:
    errors: List[str] = []
    n, m = inst.n, inst.m
    seen = bytearray(n)
    dup_cnt = 0
    oob_cnt = 0

    for j in selected_indices:
        jj = int(j)
        if jj < 0 or jj >= n:
            oob_cnt += 1
            if oob_cnt <= 5:
                errors.append(f"Item index {jj} out of range 0..{n-1}")
            continue
        if seen[jj]:
            dup_cnt += 1
            if dup_cnt <= 5:
                errors.append(f"Duplicate item index {jj}")
            continue
        seen[jj] = 1

    total_profit = 0
    usage = [0] * m
    for j in range(n):
        if seen[j]:
            total_profit += inst.profits[j]
            for i in range(m):
                usage[i] += inst.weights[i][j]

    cap_violations = 0
    max_excess = 0
    for i in range(m):
        if usage[i] > inst.capacities[i]:
            cap_violations += 1
            ex = usage[i] - inst.capacities[i]
            if ex > max_excess:
                max_excess = ex
            if cap_violations <= 5:
                errors.append(f"Dimension {i} capacity violated: used {usage[i]} > cap {inst.capacities[i]}")

    drift = 0
    if claimed_obj is not None and total_profit != int(claimed_obj):
        drift = total_profit - int(claimed_obj)
        errors.append(f"Objective drift: verified {total_profit} != claimed {claimed_obj}")

    return {
        "valid": len(errors) == 0,
        "name": inst.name,
        "n": n,
        "m": m,
        "selected_count": sum(seen),
        "verified_obj": total_profit,
        "claimed_obj": claimed_obj,
        "drift": drift,
        "cap_violations": cap_violations,
        "max_excess": max_excess,
        "dup_cnt": dup_cnt,
        "oob_cnt": oob_cnt,
        "errors": errors,
    }


def build_registry(data_dir: Path) -> Dict[str, Dict]:
    cb_ga, lp_ub = parse_mkcbres(data_dir / "mkcbres.txt")
    reg: Dict[str, Dict] = {}
    for k in range(1, 10):
        fpath = data_dir / f"mknapcb{k}.txt"
        insts = parse_orlib_file(fpath)
        assert len(insts) == 30, f"Expected 30 instances in {fpath.name}, got {len(insts)}"
        for inst in insts:
            assert inst.name in cb_ga and inst.name in lp_ub, f"Missing {inst.name} in mkcbres.txt"
            reg[inst.name] = {
                "name": inst.name,
                "file": inst.file_name,
                "file_idx": k,
                "inst_idx": inst.inst_idx,
                "m": inst.m,
                "n": inst.n,
                "alpha": inst.alpha,
                "family": f"OR{inst.m}x{inst.n}",
                "cb97_ref": int(cb_ga[inst.name]),
                "lp_ub": float(lp_ub[inst.name]),
                "lp_ub_floor": int(lp_ub[inst.name]),
                "sum_profits": int(sum(inst.profits)),
            }
    assert len(reg) == 270, f"Expected 270 Chu-Beasley MKP instances, got {len(reg)}"
    (data_dir / "mkp_registry.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return reg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-registry", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--cert", type=Path)
    args = ap.parse_args()

    if args.build_registry:
        reg = build_registry(args.data_dir)
        print(f"BUILT_MKP_REGISTRY n={len(reg)} families={sorted({v['family'] for v in reg.values()})}")
        return 0

    if args.cert:
        cdata = json.loads(args.cert.read_text(encoding="utf-8"))
        insts = parse_orlib_file(args.data_dir / cdata["file"])
        inst = insts[int(cdata["inst_idx"])]
        assert inst.name == cdata["name"]
        ver = verify_mkp_solution(inst, cdata["selected"], claimed_obj=int(cdata["obj"]))
        print(json.dumps(ver))
        return 0 if ver["valid"] else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
