#!/usr/bin/env python3
"""Top-level §10-traced orchestrator for Jean's Follow-Up Tasks 1 & 2 (`scsailor-jean-followup-tasks12-20261219`).

Executes both follow-up tasks sequentially inside a single `run_traced.py` provenance trace on CPU:
  - Task 1 (`task1_tahoe_plate_complete.py`): Complete Tahoe-100M plate-matched non-neural baseline
    comparison (`Pooled+unified`, `Plate+unified`, `Orig:unified`, `IR:unified`, plus all 4 individual
    architectures) across 9-metrics, 4-part orthogonal MSE, R1 Hallmark rankings, tail risk, Test A,
    SW480 vs HepG2/C3A, Level-B response magnitude recovery, and exact telescoping neural attribution.
  - Task 2 (`task2_parse_celltype_baseline.py`): Parse PBMC cell-type-matched non-neural baseline
    (`CellType+unified` and equal-donor `CellType_eq+unified`, plus `*_ct_refit` sensitivity arms)
    under strict donor holdout across exact `.npz` 9-metrics, 5-model Section 5, Hallmark rankings,
    and Level-B / Level-A response magnitude recovery with 12-donor paired bootstrap 95% CIs.

After both tasks complete, verifies frozen `unified_offset.py` SHA-256, checks all 19 generated CSVs
for unexpected `±Inf` values (allowing `+Inf` strictly on ridge penalty hyperparameter columns
`lam_gene`, `lam_global`, `*_lam_gene`, `*_lam_global`), asserts `<= 1e-12` parity against `r03`,
copies `LOCKED_PROTOCOL.md`, `SCHEMA.md`, and `README.md`, and emits `CHECKS.json` and
`SHA256_MANIFEST.csv`.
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
EXPECTED_UNIFIED_OFFSET_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import task1_tahoe_plate_complete as T1
import task2_parse_celltype_baseline as T2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def is_valid_posinf_lambda_col(col: str) -> bool:
    return col in ("lam_gene", "lam_global") or col.endswith(("_lam_gene", "_lam_global"))


def run_integrity_audit(res_dir: Path, t1_chk: dict, t2_chk: dict) -> dict:
    audit: dict = {}

    uo_path = REF_THREE_DIR / "unified_offset.py"
    uo_sha = sha256_file(uo_path)
    assert uo_sha == EXPECTED_UNIFIED_OFFSET_SHA256, f"unified_offset.py hash drift: {uo_sha}"
    assert t1_chk.get("unified_offset_sha256") == EXPECTED_UNIFIED_OFFSET_SHA256
    assert t2_chk.get("unified_offset_sha256") == EXPECTED_UNIFIED_OFFSET_SHA256
    audit["unified_offset_py_sha256"] = uo_sha
    audit["unified_offset_py_sha256_verified"] = True

    expected_t1_csvs = [
        "t1_tahoe_9metric_levels.csv",
        "t1_tahoe_9metric_paired_deltas.csv",
        "t1_tahoe_rankings_levels.csv",
        "t1_tahoe_rankings_paired_deltas.csv",
        "t1_tahoe_tail_risk_and_testA.csv",
        "t1_tahoe_magnitude_levels.csv",
        "t1_tahoe_magnitude_paired_deltas.csv",
        "t1_tahoe_magnitude_attribution.csv",
        "t1_tahoe_master_comparison.csv",
    ]
    expected_t2_csvs = [
        "t2_parse_celltype_diagnostics.csv",
        "t2_parse_9metric_levels.csv",
        "t2_parse_9metric_paired_deltas.csv",
        "t2_parse_5models_vs_celltype.csv",
        "t2_parse_hallmark_rankings.csv",
        "t2_parse_hallmark_paired_deltas.csv",
        "t2_parse_magnitude_recovery.csv",
        "t2_parse_magnitude_paired_deltas.csv",
        "t2_parse_levelA_magnitude.csv",
        "t2_parse_master_comparison.csv",
    ]
    for fn in expected_t1_csvs + expected_t2_csvs:
        assert (res_dir / fn).is_file(), f"Missing expected result CSV: {fn}"

    csv_files = sorted(p for p in res_dir.glob("*.csv") if p.name != "SHA256_MANIFEST.csv")
    assert len(csv_files) == 19, f"Expected 19 result CSVs, found {len(csv_files)}"

    inf_violations = []
    row_counts: dict[str, int] = {}
    for cp in csv_files:
        df = pd.read_csv(cp, float_precision="round_trip")
        row_counts[cp.name] = int(len(df))
        assert len(df) > 0, f"Empty CSV emitted: {cp.name}"
        for col in df.select_dtypes(include=[np.number]).columns:
            arr = df[col].to_numpy(np.float64)
            if is_valid_posinf_lambda_col(col):
                if np.any(np.isneginf(arr)):
                    inf_violations.append(f"{cp.name}:{col}(-inf)")
            elif np.any(np.isinf(arr)):
                inf_violations.append(f"{cp.name}:{col}")
    assert len(inf_violations) == 0, f"Unexpected infinite values detected: {inf_violations}"

    t1_max_par = float(t1_chk["parity_r03_overall_max_diff"])
    t2_max_par = max(
        float(t2_chk["r03_parity_9metric_levels_max_diff"]),
        float(t2_chk["r03_parity_9metric_deltas_max_diff"]),
        float(t2_chk["r03_parity_sec5_5models_max_diff"]),
        float(t2_chk["r03_parity_hallmark_rankings_max_diff"]),
        float(t2_chk["r03_parity_magnitude_recovery_max_diff"]),
        float(t2_chk["r03_parity_levelA_parse_max_diff"]),
    )
    assert t1_max_par <= 1e-12, f"Task 1 r03 parity exceeded 1e-12: {t1_max_par}"
    assert t2_max_par <= 1e-12, f"Task 2 r03 parity exceeded 1e-12: {t2_max_par}"

    audit["n_result_csvs_checked"] = len(csv_files)
    audit["csv_row_counts"] = row_counts
    audit["zero_unexpected_inf_across_all_csvs"] = True
    audit["task1_r03_overall_max_diff"] = t1_max_par
    audit["task2_r03_overall_max_diff"] = t2_max_par
    audit["licence_partition"] = {
        "CC_BY_4_0_tahoe_t1_csvs": expected_t1_csvs,
        "CC_BY_NC_4_0_parse_t2_csvs": expected_t2_csvs,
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
    ap = argparse.ArgumentParser(description="Unified §10 orchestrator for Jean Follow-Up Tasks 1 & 2")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    t1_checks: dict = {}
    T1.run_task1(res_dir, t1_checks)

    t2_checks: dict = {}
    T2.run_task2(res_dir, t2_checks)

    for doc_name in ("LOCKED_PROTOCOL.md", "SCHEMA.md", "README.md"):
        src = HERE / doc_name
        if src.exists():
            shutil.copy2(src, out_dir / doc_name)
            if doc_name in ("LOCKED_PROTOCOL.md", "SCHEMA.md"):
                shutil.copy2(src, res_dir / doc_name)

    t1_chk_disk = json.loads((res_dir / "t1_checks.json").read_text())
    t2_chk_disk = json.loads((res_dir / "t2_checks.json").read_text())
    audit = run_integrity_audit(res_dir, t1_chk_disk, t2_chk_disk)

    all_checks = {
        "suite": "scsailor-jean-followup-tasks12-20261219",
        "total_wall_sec": float(time.monotonic() - t0),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "audit": audit,
        "task1_checks": t1_chk_disk,
        "task2_checks": t2_chk_disk,
    }
    (res_dir / "CHECKS.json").write_text(json.dumps(all_checks, indent=2) + "\n")
    n_hashed = write_sha256_manifest(res_dir)
    print(
        f"\n=== [JEAN FOLLOW-UP TASKS 1 & 2 COMPLETE & VERIFIED] files_hashed={n_hashed}, "
        f"wall={all_checks['total_wall_sec']:.1f}s, peak_rss={all_checks['peak_rss_mb']:.1f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
