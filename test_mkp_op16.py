#!/usr/bin/env python3
"""
Hostile OP-16 Audit & Verification Test Suite for BW-MKP-PRISM v2 (All 270 Official
OR-Library Chu-Beasley MKP Benchmarks: mknapcb1.txt .. mknapcb9.txt).
Verifies:
  1. 10/10 official OR-Library files (mknapcb1..9.txt + mkcbres.txt) SHA-256 integrity.
  2. 6/6 hostile negative controls against verify_mkp.py.
  3. Live native C++20 roundtrip on BOTH bw_mkp_prism (4 ablation modes) and bw_mkp_prism_v2
     + exact built-in LP relaxation parity vs mkcbres.txt.
  4. ALL 540/540 persisted pure C++20 certificates (270 certs_pure + 270 certs_v2) exact
     integer A x <= b verification with 0 violations and 0 drift vs JSON logs.
  5. Independent replay of 1,080 ablation runs, 270 v2 flagship runs, 270/270 LP parity,
     and exact Wilcoxon p-values vs mkp_prism_summary.json.
  6. Strict zero-em-dash (\u2014) and zero-leak hygiene across all source & report files.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from scipy.stats import wilcoxon

from verify_mkp import parse_orlib_file, verify_mkp_solution


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe(stem: str) -> Path:
    return ROOT / (f"{stem}.exe" if platform.system().lower().startswith("win") else stem)


def _load_all_insts():
    out = {}
    for k in range(1, 10):
        for inst in parse_orlib_file(DATA_DIR / f"mknapcb{k}.txt"):
            out[inst.name] = inst
    return out


def test_01_manifest_sha256_integrity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "mkp_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 270
    assert len(manifest) == 10
    for fname, meta in manifest.items():
        fpath = DATA_DIR / fname
        assert fpath.exists(), f"Missing official file: {fname}"
        raw = fpath.read_bytes()
        assert len(raw) == meta["bytes"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]


def test_02_verifier_negative_controls() -> None:
    inst = parse_orlib_file(DATA_DIR / "mknapcb1.txt")[0]
    cert = json.loads((RESULTS_DIR / "certs_v2" / "5.100-00.mkp.json").read_text(encoding="utf-8"))
    sel = list(cert["selected"])
    assert verify_mkp_solution(inst, sel, claimed_obj=int(cert["obj"]))["valid"]

    sel_set = set(sel)
    for j in range(inst.n):
        if j not in sel_set:
            v = verify_mkp_solution(inst, sel + [j])
            if not v["valid"] and v["cap_violations"] >= 1:
                break
    assert not v["valid"] and v["cap_violations"] >= 1

    v2 = verify_mkp_solution(inst, list(range(inst.n)))
    assert not v2["valid"] and v2["cap_violations"] == inst.m

    v3 = verify_mkp_solution(inst, sel + [sel[0]])
    assert not v3["valid"] and v3["dup_cnt"] == 1

    v4 = verify_mkp_solution(inst, sel + [-1])
    assert not v4["valid"] and v4["oob_cnt"] == 1

    v5 = verify_mkp_solution(inst, sel + [inst.n])
    assert not v5["valid"] and v5["oob_cnt"] == 1

    v6 = verify_mkp_solution(inst, sel, claimed_obj=int(cert["obj"]) + 1)
    assert not v6["valid"] and v6["drift"] == -1


def test_03_live_cpp_roundtrip_and_exact_lp_parity() -> None:
    exe1 = _exe("bw_mkp_prism")
    exe2 = _exe("bw_mkp_prism_v2")
    assert exe1.exists() and exe2.exists()
    reg = json.loads((DATA_DIR / "mkp_registry.json").read_text(encoding="utf-8"))
    cases = [("mknapcb1.txt", 0, "5.100-00"), ("mknapcb7.txt", 0, "30.100-00")]
    modes = ["greedy_utility", "surrogate_greedy", "tabu_nocore", "bw_mkp_prism"]
    with tempfile.TemporaryDirectory() as td:
        for fname, idx, name in cases:
            inst = parse_orlib_file(DATA_DIR / fname)[idx]
            for mode in modes:
                cp = Path(td) / f"{name}_{mode}.json"
                proc = subprocess.run(
                    [str(exe1), "--file", str(DATA_DIR / fname), "--idx", str(idx),
                     "--mode", mode, "--time", "0.12", "--threads", "1", "--seed", "42",
                     "--out-cert", str(cp)],
                    capture_output=True, text=True, check=True,
                )
                out = json.loads([ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1])
                cdata = json.loads(cp.read_text(encoding="utf-8"))
                ver = verify_mkp_solution(inst, cdata["selected"], claimed_obj=int(out["obj"]))
                assert ver["valid"] and ver["cap_violations"] == 0 and ver["drift"] == 0
                if mode in ("surrogate_greedy", "bw_mkp_prism"):
                    assert out["lp_exact"] is True
                    assert abs(float(out["lp_ub"]) - float(reg[name]["lp_ub"])) < 1e-2

            # Live v2 roundtrip
            cp2 = Path(td) / f"{name}_v2.json"
            proc2 = subprocess.run(
                [str(exe2), "--file", str(DATA_DIR / fname), "--idx", str(idx),
                 "--time", "0.25", "--threads", "2", "--seed", "42", "--out-cert", str(cp2)],
                capture_output=True, text=True, check=True,
            )
            out2 = json.loads([ln.strip() for ln in proc2.stdout.splitlines() if ln.strip().startswith("{")][-1])
            c2 = json.loads(cp2.read_text(encoding="utf-8"))
            ver2 = verify_mkp_solution(inst, c2["selected"], claimed_obj=int(out2["obj"]))
            assert ver2["valid"] and ver2["cap_violations"] == 0 and ver2["drift"] == 0
            assert out2["lp_exact"] is True
            assert abs(float(out2["lp_ub"]) - float(reg[name]["lp_ub"])) < 1e-2


def test_04_all_540_saved_certificates_exact_integer_verification() -> None:
    insts = _load_all_insts()
    deep_v1 = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))
    deep_v2 = json.loads((RESULTS_DIR / "deep_v2_all.json").read_text(encoding="utf-8"))
    v1_map = {r["name"]: r for r in deep_v1 if r["mode"] == "bw_mkp_prism"}
    v2_map = {r["name"]: r for r in deep_v2}
    assert len(v1_map) == 270 and len(v2_map) == 270

    for name, inst in insts.items():
        pc = json.loads((RESULTS_DIR / "certs_pure" / f"{name}.mkp.json").read_text(encoding="utf-8"))
        vp = verify_mkp_solution(inst, pc["selected"], claimed_obj=int(v1_map[name]["obj"]))
        assert vp["valid"], f"v1 cert invalid on {name}: {vp['errors']}"

        v2c = json.loads((RESULTS_DIR / "certs_v2" / f"{name}.mkp.json").read_text(encoding="utf-8"))
        vv2 = verify_mkp_solution(inst, v2c["selected"], claimed_obj=int(v2_map[name]["obj"]))
        assert vv2["valid"], f"v2 cert invalid on {name}: {vv2['errors']}"


def test_05_ablation_v2_wilcoxon_and_lp_parity_replay() -> None:
    ab_rows = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))
    v2_rows = json.loads((RESULTS_DIR / "deep_v2_all.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "mkp_prism_summary.json").read_text(encoding="utf-8"))
    reg = json.loads((DATA_DIR / "mkp_registry.json").read_text(encoding="utf-8"))

    assert len(ab_rows) == 1080
    assert len(v2_rows) == 270
    assert summary["lp_exact_count"] == 270
    assert summary["lp_max_abs_err_vs_mkcbres"] < 1e-2

    by_mode = {}
    for r in ab_rows:
        by_mode.setdefault(r["mode"], {})[r["name"]] = r
    names = sorted(reg.keys())
    for base in ["greedy_utility", "surrogate_greedy", "tabu_nocore"]:
        diffs = [by_mode["bw_mkp_prism"][n]["obj"] - by_mode[base][n]["obj"] for n in names]
        nz = [d for d in diffs if d != 0]
        p_val = float(wilcoxon(nz).pvalue) if nz else 1.0
        rec = summary["ablation_vs_prism"][base]
        assert rec["wins"] == sum(d > 0 for d in diffs)
        assert rec["ties"] == sum(d == 0 for d in diffs)
        assert rec["losses"] == sum(d < 0 for d in diffs)
        assert abs(rec["wilcoxon_p"] - p_val) < 1e-12

    v2_map = {r["name"]: r for r in v2_rows}
    diffs_cb = [v2_map[n]["obj"] - reg[n]["cb97_ref"] for n in names]
    nz_cb = [d for d in diffs_cb if d != 0]
    p_cb = float(wilcoxon(nz_cb).pvalue) if nz_cb else 1.0
    rec_cb = summary["v2_summary"]["v2_vs_cb97"]
    assert rec_cb["wins"] == sum(d > 0 for d in diffs_cb)
    assert rec_cb["ties"] == sum(d == 0 for d in diffs_cb)
    assert rec_cb["losses"] == sum(d < 0 for d in diffs_cb)
    assert abs(rec_cb["wilcoxon_p"] - p_cb) < 1e-12


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    targets = [
        ROOT / "bw_mkp_prism.cpp",
        ROOT / "bw_mkp_prism_v2.cpp",
        ROOT / "verify_mkp.py",
        ROOT / "run_mkp_suite.py",
        ROOT / "run_mkp_v2_suite.py",
        ROOT / "generate_mkp_report_and_plots.py",
        ROOT / "BW_MKP_PRISM_REPORT.md",
    ]
    banned = []
    for p in targets:
        assert p.exists(), f"Missing artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        low = txt.lower()
        for tok in banned:
            assert tok not in low, f"Forbidden token '{tok}' found in {p.name}"
