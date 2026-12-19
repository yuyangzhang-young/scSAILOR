#!/usr/bin/env python3
"""Top-level §10-traced orchestrator for `scsailor-jean-step-further-20261219`.

Executes all three follow-up experiments sequentially inside a single `run_traced.py`
provenance trace strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2`):
  1. `tahoe_step_further.py`: Single-pass Tahoe-100M (`F1–F3`, `42` solid-tumor lines, `0` CML)
     runner for Experiment A (Organ-of-origin EB matching + LOLO LinearRidge ladder) and
     Experiment B (zero-retraining single-context inductive stratum debiasing `Arm B1`,
     exact inner-recentered operator-trace OOF ridge shrinkage `Arm B2` / `Arm B2_demem`,
     and segregated secondary unlabeled cohort anchoring `Arm B3`).
  2. `parse_step_further.py`: Single-pass Parse PBMC (`G1–G3`, `12` donors x `3` cell types
     x `87` cytokines, strict `0` `C_ref` `H10–H12` exposure in training/calibration)
     runner for Experiment A (8-donor LODO within-cell-type and multi-task LinearRidge ladder)
     and Experiment B (`Arms B1, B2, B2_demem, B3` on `CellType+unified` and `CellType_eq+unified`).
  3. `expC_mixseq_ladder_and_scaling.py`: External `MIX-seq` 24h (`160` solid-tumor cell lines
     x `13` oncology small molecules across `4` pools, `0` CML) 5-rung non-neural attribution
     ladder (including `100%` zero-test-metadata rungs) and 5-chain nested deterministic
     training sample-size scaling curve at `N_train in {8, 14, 28, 56, 107}`.

After all three runners complete, verifies frozen `unified_offset.py` and `McFarlandTsherniak2020.h5ad`
SHA-256 digests, checks all 39 generated CSVs for unexpected `±Inf` values, asserts `<= 1e-12`
parity against `jean-three-analyses-20261219-r03` and `jean-followup-tasks12-20261219-r02`,
records the explicit `CC BY 4.0` vs `CC BY-NC 4.0` licence partition, copies `LOCKED_PROTOCOL.md`,
`SCHEMA.md`, and `README.md`, and seals `CHECKS.json` and `SHA256_MANIFEST.csv`.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import hashlib
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SCSAILOR_STUDY_ROOT", "."))
REF_THREE_DIR = STUDY / "deliverables/scsailor-jean-three-analyses-20261219"
MIXSEQ_H5AD = Path(os.environ.get("SCSAILOR_MIXSEQ_H5AD", "data/external/McFarlandTsherniak2020.h5ad"))

EXPECTED_UNIFIED_OFFSET_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"
EXPECTED_MIXSEQ_SHA256 = "94a7240047b9ce6822dc2aa1e7a66c1fd8b00be842e5a95fc72cbeb6f2834d2c"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import expC_mixseq_ladder_and_scaling as EXPC
import parse_step_further as PARSE_SF
import tahoe_step_further as TAHOE_SF


EXPECTED_TAHOE_CSVS = [
    "expA_tahoe_organ_and_ridge_diagnostics.csv",
    "expA_tahoe_9metric_levels.csv",
    "expA_tahoe_9metric_paired_deltas.csv",
    "expA_tahoe_rankings_levels.csv",
    "expA_tahoe_rankings_paired_deltas.csv",
    "expA_tahoe_tail_risk_and_testA.csv",
    "expA_tahoe_magnitude_levels.csv",
    "expA_tahoe_magnitude_paired_deltas.csv",
    "expA_tahoe_ladder_attribution.csv",
    "expB_tahoe_calibration_diagnostics.csv",
    "expB_tahoe_9metric_4part_levels.csv",
    "expB_tahoe_9metric_4part_paired_deltas.csv",
    "expB_tahoe_rankings_and_tail.csv",
    "expB_tahoe_magnitude_recovery.csv",
    "expB_tahoe_master_comparison.csv",
]

EXPECTED_PARSE_CSVS = [
    "expA_parse_ridge_diagnostics.csv",
    "expA_parse_9metric_levels.csv",
    "expA_parse_9metric_paired_deltas.csv",
    "expA_parse_5models_vs_ladder.csv",
    "expA_parse_hallmark_rankings.csv",
    "expA_parse_hallmark_paired_deltas.csv",
    "expA_parse_magnitude_recovery.csv",
    "expA_parse_magnitude_paired_deltas.csv",
    "expA_parse_ladder_attribution.csv",
    "expB_parse_calibration_diagnostics.csv",
    "expB_parse_9metric_levels.csv",
    "expB_parse_9metric_paired_deltas.csv",
    "expB_parse_hallmark_rankings.csv",
    "expB_parse_magnitude_recovery.csv",
    "expB_parse_master_comparison.csv",
]

EXPECTED_MIXSEQ_CSVS = [
    "expC_mixseq_cohort_and_classification_audit.csv",
    "expC_mixseq_ladder_9metric_and_4part_levels.csv",
    "expC_mixseq_ladder_9metric_and_4part_paired_deltas.csv",
    "expC_mixseq_ladder_hallmark_and_magnitude_levels.csv",
    "expC_mixseq_ladder_hallmark_and_magnitude_paired_deltas.csv",
    "expC_mixseq_ladder_fullpool_diagnostic.csv",
    "expC_mixseq_scaling_per_subsample.csv",
    "expC_mixseq_scaling_summary_and_deltas.csv",
    "expC_mixseq_per_drug_scaling_and_selectivity.csv",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def is_valid_posinf_hyperparam_col(col: str) -> bool:
    exact_ok = {
        "lam_gene",
        "lam_global",
        "best_lambda",
        "best_lambda_gw",
        "best_lambda_gl",
        "tau_organ_known",
        "tau_organ_inferred",
        "tau_organ_soft",
        "alpha_ridge_dc",
        "alpha_ridge_dc_perdrug_median",
        "alpha_ct",
        "alpha_ct_eq",
        "alpha_mt_ct",
        "alpha_mt_ct_eq",
        "median_finite_alpha",
        "best_m0",
    }
    if col in exact_ok:
        return True
    if col.endswith(("_lam_gene", "_lam_global", "_best_lambda")):
        return True
    return False


def run_integrity_audit(res_dir: Path, tahoe_chk: dict, parse_chk: dict, expc_chk: dict) -> dict:
    audit: dict = {}

    uo_sha = sha256_file(REF_THREE_DIR / "unified_offset.py")
    mix_sha = sha256_file(MIXSEQ_H5AD)
    assert uo_sha == EXPECTED_UNIFIED_OFFSET_SHA256, f"unified_offset.py hash drift: {uo_sha}"
    assert mix_sha == EXPECTED_MIXSEQ_SHA256, f"MIX-seq h5ad hash drift: {mix_sha}"
    assert tahoe_chk.get("unified_offset_sha256") == EXPECTED_UNIFIED_OFFSET_SHA256
    assert parse_chk.get("unified_offset_sha256") == EXPECTED_UNIFIED_OFFSET_SHA256
    assert expc_chk.get("unified_offset_sha256") == EXPECTED_UNIFIED_OFFSET_SHA256
    assert expc_chk.get("mixseq_h5ad_sha256") == EXPECTED_MIXSEQ_SHA256
    audit["unified_offset_py_sha256"] = uo_sha
    audit["mixseq_h5ad_sha256"] = mix_sha
    audit["frozen_inputs_verified"] = True

    all_expected = EXPECTED_TAHOE_CSVS + EXPECTED_PARSE_CSVS + EXPECTED_MIXSEQ_CSVS
    for fn in all_expected:
        assert (res_dir / fn).is_file(), f"Missing expected result CSV: {fn}"

    csv_files = sorted(p for p in res_dir.glob("*.csv") if p.name != "SHA256_MANIFEST.csv")
    assert len(csv_files) == len(all_expected), (
        f"Expected {len(all_expected)} result CSVs, found {len(csv_files)}: "
        f"{sorted(set(p.name for p in csv_files) ^ set(all_expected))}"
    )

    inf_violations: list[str] = []
    row_counts: dict[str, int] = {}
    for cp in csv_files:
        df = pd.read_csv(cp, float_precision="round_trip")
        row_counts[cp.name] = int(len(df))
        assert len(df) > 0, f"Empty CSV emitted: {cp.name}"
        for col in df.select_dtypes(include=[np.number]).columns:
            arr = df[col].to_numpy(np.float64)
            if is_valid_posinf_hyperparam_col(col):
                if np.any(np.isneginf(arr)):
                    inf_violations.append(f"{cp.name}:{col}(-inf)")
            elif np.any(np.isinf(arr)):
                inf_violations.append(f"{cp.name}:{col}")
    assert len(inf_violations) == 0, f"Unexpected infinite values detected: {inf_violations}"

    tahoe_par = float(tahoe_chk["parity_r02_overall_max_diff"])
    parse_par = float(parse_chk["parity_r02_overall_max_diff"])
    expc_par = float(expc_chk["r03_parity_overall_max_diff"])
    assert tahoe_par <= 1e-12, f"Tahoe parity vs tasks12-r02 exceeded 1e-12: {tahoe_par}"
    assert parse_par <= 1e-12, f"Parse parity vs tasks12-r02 exceeded 1e-12: {parse_par}"
    assert expc_par <= 1e-12, f"MIX-seq parity vs r03 exceeded 1e-12: {expc_par}"

    # Verify single-context inductive invariance <= 1e-13 (IEEE-754 dgemm vs dgemv) and memorized-noise trace <= 1e-12
    assert float(tahoe_chk["expB_single_context_invariance_max_diff"]) <= 1e-13
    assert float(parse_chk["expB_single_context_invariance_max_diff"]) <= 1e-13
    assert float(tahoe_chk["expB_max_memorized_noise_trace"]) <= 1e-12
    assert float(parse_chk["expB_max_memorized_noise_trace"]) <= 1e-12
    assert float(parse_chk["expB_h7_h9_invariance_max_diff"]) == 0.0
    assert bool(expc_chk["zero_cml_lines_in_entire_h5ad"]) is True

    audit["n_result_csvs_checked"] = len(csv_files)
    audit["csv_row_counts"] = row_counts
    audit["zero_unexpected_inf_across_all_csvs"] = True
    audit["tahoe_r02_overall_max_diff"] = tahoe_par
    audit["parse_r02_overall_max_diff"] = parse_par
    audit["mixseq_r03_overall_max_diff"] = expc_par
    audit["licence_partition"] = {
        "CC_BY_4_0_tahoe_and_mixseq_csvs": EXPECTED_TAHOE_CSVS + EXPECTED_MIXSEQ_CSVS,
        "CC_BY_NC_4_0_parse_csvs": EXPECTED_PARSE_CSVS,
    }
    return audit


def write_sha256_manifest(res_dir: Path) -> int:
    rows = []
    for p in sorted(res_dir.iterdir()):
        if p.is_file() and p.name != "SHA256_MANIFEST.csv":
            rows.append(
                {
                    "file": p.name,
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    pd.DataFrame(rows).to_csv(res_dir / "SHA256_MANIFEST.csv", index=False)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified §10 orchestrator for scsailor-jean-step-further-20261219")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    tahoe_checks: dict = {}
    TAHOE_SF.run_tahoe_step_further(res_dir, tahoe_checks)

    parse_checks: dict = {}
    PARSE_SF.run_parse_step_further(res_dir, parse_checks)

    expc_checks: dict = {}
    EXPC.run_expC(res_dir, expc_checks)

    for doc_name in ("LOCKED_PROTOCOL.md", "SCHEMA.md", "README.md"):
        src = HERE / doc_name
        if src.exists():
            shutil.copy2(src, out_dir / doc_name)
            if doc_name in ("LOCKED_PROTOCOL.md", "SCHEMA.md"):
                shutil.copy2(src, res_dir / doc_name)

    tahoe_chk_disk = json.loads((res_dir / "tahoe_checks.json").read_text())
    parse_chk_disk = json.loads((res_dir / "parse_checks.json").read_text())
    expc_chk_disk = json.loads((res_dir / "expC_checks.json").read_text())
    audit = run_integrity_audit(res_dir, tahoe_chk_disk, parse_chk_disk, expc_chk_disk)

    all_checks = {
        "suite": "scsailor-jean-step-further-20261219",
        "total_wall_sec": float(time.monotonic() - t0),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "audit": audit,
        "tahoe_checks": tahoe_chk_disk,
        "parse_checks": parse_chk_disk,
        "expC_checks": expc_chk_disk,
    }
    (res_dir / "CHECKS.json").write_text(json.dumps(all_checks, indent=2) + "\n")
    n_hashed = write_sha256_manifest(res_dir)
    print(
        f"\n=== [JEAN STEP-FURTHER SUITE COMPLETE & VERIFIED] files_hashed={n_hashed}, "
        f"wall={all_checks['total_wall_sec']:.1f}s, peak_rss={all_checks['peak_rss_mb']:.1f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
