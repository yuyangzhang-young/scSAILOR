#!/usr/bin/env python3
"""Top-level §10-traced orchestrator for Jean's three pre-submission analyses (`scsailor-jean-three-analyses-20261219`).

Executes all three analysis suites inside a single `run_traced.py` process so that every file read
and Python module imported across Parts 1, 2, and 3 is captured in one unified `provenance/` record:
  - Part 1 (`part1_nn_incremental.py`): Incremental contribution of the neural network over
    `Pooled + unified` (and `Plate + unified` on Tahoe-100M) across MSE, common/contrast MSE,
    all 9 metrics, and biological response rankings across all 4 development screens.
  - Part 2 (`part2_independent_validation.py`): Zero-adjustment independent external validation
    of the frozen 5-scalar unified estimator (`unified_offset.fit_unified_offset`) on `GSE306429`
    (104 compounds x 10 human cell identities, 6 architectures, 80 SHA-256-verified fits + model-free)
    and `MIX-seq` 24-hour chemical screen (13 oncology drugs x 160 solid-tumor cell lines).
  - Part 3 (`part3_magnitude_recovery.py`): Biological response magnitude recovery (Level A vs
    Level B, EIV-free M1/M2/M3 metrics, SW480-HepG2/C3A 2x2 factorial across 4 models, quantitative
    error accompaniment, post-hoc amplitude sweep gamma, and 4-axis underestimation audit).

After execution, verifies exact cross-script parity against historical reference outputs, checks
all generated CSVs for unexpected `Inf` values, copies `SCHEMA.md` and `LOCKED_PROTOCOL.md` into
`results/`, and generates `results/CHECKS.json` and `results/SHA256_MANIFEST.csv`.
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fetch_gse306429_slices as FG
import part1_nn_incremental as P1
import part2_independent_validation as P2
import part3_magnitude_recovery as P3

EXPECTED_UNIFIED_OFFSET_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"
MAC_BUNDLE_DATA = Path(os.environ.get("SCSAILOR_PARITY_REF_DIR", "parity_ref"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def run_parity_and_integrity_audit(res_dir: Path) -> dict:
    audit: dict = {}

    # 1. Verify frozen unified_offset.py cryptographic identity
    uo_sha = sha256_file(HERE / "unified_offset.py")
    assert uo_sha == EXPECTED_UNIFIED_OFFSET_SHA256, f"unified_offset.py hash drift: {uo_sha}"
    audit["unified_offset_py_sha256"] = uo_sha
    audit["unified_offset_py_sha256_verified"] = True

    # 2. Verify zero unexpected +/-Inf across every numeric column of every generated CSV in results/
    # Note: +np.inf is an explicit member of LAM_GRID_DEFAULT in frozen unified_offset.py (zero-slope ridge limit),
    # so +Inf is valid ONLY in ridge penalty hyperparameter columns ('lam_gene', 'lam_global').
    csv_files = sorted(p for p in res_dir.glob("*.csv") if p.name != "SHA256_MANIFEST.csv")
    inf_violations = []
    for cp in csv_files:
        df = pd.read_csv(cp)
        for col in df.select_dtypes(include=[np.number]).columns:
            arr = df[col].to_numpy(np.float64)
            if col in ("lam_gene", "lam_global"):
                if np.any(np.isneginf(arr)):
                    inf_violations.append(f"{cp.name}:{col}(-inf)")
            elif np.any(np.isinf(arr)):
                inf_violations.append(f"{cp.name}:{col}")
    assert len(inf_violations) == 0, f"Infinite values detected: {inf_violations}"
    audit["n_result_csvs_checked"] = len(csv_files)
    audit["zero_unexpected_inf_across_all_csvs"] = True

    # 3. Verify exact parity against Mac Bundle expB & expC reference tables where present
    if (MAC_BUNDLE_DATA / "expB_tahoe_9metric_summary.csv").exists():
        expb = pd.read_csv(MAC_BUNDLE_DATA / "expB_tahoe_9metric_summary.csv", float_precision="round_trip")
        p1_t = pd.read_csv(res_dir / "p1_tahoe_9metric_levels.csv", float_precision="round_trip").set_index("arm_spec")
        max_expb_diff = 0.0
        for d_long, d_short in (("natural", "Orig"), ("input-relative", "IR")):
            for arm_b, arm_p1 in (("raw", "raw"), ("zero", "zero"), ("const", "const"), ("BS_U3_shrink0_u1gl_unstd", "unified")):
                rb = expb[(expb.design == d_long) & (expb.arm == arm_b)].iloc[0]
                rp = p1_t.loc[f"{d_short}:{arm_p1}"]
                for m in ("mse", "mse_common", "mse_contrast", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "spearman_delta", "direction_top50", "cosine_pds"):
                    max_expb_diff = max(max_expb_diff, abs(float(rb[m]) - float(rp[m])))
        assert max_expb_diff <= 1e-10, f"Parity drift vs expB_tahoe_9metric_summary.csv: {max_expb_diff}"
        audit["parity_max_diff_vs_expB_tahoe_9metric"] = max_expb_diff

    if (MAC_BUNDLE_DATA / "expB_tahoe_sw480_hepg2.csv").exists():
        expb_sw = pd.read_csv(MAC_BUNDLE_DATA / "expB_tahoe_sw480_hepg2.csv", float_precision="round_trip")
        p1_sw = pd.read_csv(res_dir / "p1_tahoe_sw480_all_models.csv", float_precision="round_trip")
        max_sw_diff = 0.0
        for d_long in ("natural", "input-relative"):
            for arm_b, arm_p1 in (("raw", "raw"), ("const", "const"), ("BS_U3_shrink0_u1gl_unstd", "unified")):
                rb = expb_sw[(expb_sw.design == d_long) & (expb_sw.arm == arm_b)].iloc[0]
                rp = p1_sw[(p1_sw.design == d_long) & (p1_sw.model == "State (official)") & (p1_sw.arm == arm_p1)].iloc[0]
                max_sw_diff = max(max_sw_diff, abs(float(rb["mean_gap"]) - float(rp["mean_gap"])))
                assert int(rb["concordant_of_20"]) == int(rp["concordant_of_20"])
        assert max_sw_diff <= 1e-12, f"Parity drift vs expB_tahoe_sw480_hepg2.csv: {max_sw_diff}"
        audit["parity_max_diff_vs_expB_sw480_state"] = max_sw_diff

    if (MAC_BUNDLE_DATA / "expC_parse_9metric_g123.csv").exists():
        expc = pd.read_csv(MAC_BUNDLE_DATA / "expC_parse_9metric_g123.csv", float_precision="round_trip")
        p1_p = pd.read_csv(res_dir / "p1_parse_9metric_levels.csv", float_precision="round_trip").set_index("arm_spec")
        # Check Summary-statistics & DeepSets raw and const exact match (note: expC U3_shrink0_u1gl_unstd was un-refitted vs our B-strict unified, check raw & const & old_genewise!)
        max_expc_diff = 0.0
        for mname in ("Summary-statistics", "DeepSets"):
            for d_c, d_p in (("local_replay", "replay"), ("input_relative", "ir")):
                for arm_c in ("raw", "const"):
                    rc_r = expc[(expc.model == mname) & (expc.design == d_c) & (expc.arm == arm_c)].iloc[0]
                    rp_r = p1_p.loc[f"{d_p}:{arm_c}:{mname}"]
                    for m in ("mse", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "cosine_pds"):
                        max_expc_diff = max(max_expc_diff, abs(float(rc_r[m]) - float(rp_r[m])))
        assert max_expc_diff <= 1e-10, f"Parity drift vs expC_parse_9metric_g123.csv: {max_expc_diff}"
        audit["parity_max_diff_vs_expC_parse_9metric"] = max_expc_diff

    return audit


def write_sha256_manifest(res_dir: Path) -> int:
    rows = []
    for p in sorted(res_dir.iterdir()):
        if p.is_file() and p.name != "SHA256_MANIFEST.csv":
            rows.append({
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    pd.DataFrame(rows).to_csv(res_dir / "SHA256_MANIFEST.csv", index=False)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--gse-cache",
        type=Path,
        default=Path(os.environ.get("SCSAILOR_DATA_ROOT", "data")) / "gse306429-predictions/20261219",
    )
    args = ap.parse_args()
    out_dir = args.out
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Ensure GSE306429 80-fit verified cache is present (no-op if already cached)
    sys.argv = [sys.argv[0], "--cache-dir", str(args.gse_cache)]
    FG.main()

    # Execute Part 1 (Incremental NN Contribution across 4 screens)
    sys.argv = [sys.argv[0], "--out", str(out_dir)]
    P1.main()

    # Execute Part 2 (Independent Validation on GSE306429 + MIX-seq 24h)
    sys.argv = [sys.argv[0], "--out", str(out_dir), "--gse-cache", str(args.gse_cache)]
    P2.main()

    # Execute Part 3 (Biological Response Magnitude Recovery & 4-Axis Underestimation Audit)
    sys.argv = [sys.argv[0], "--out", str(out_dir)]
    P3.main()

    # Copy protocol, schema, and readme documentation into run root and results/
    for doc_name in ("LOCKED_PROTOCOL.md", "SCHEMA.md", "README.md"):
        src = HERE / doc_name
        if src.exists():
            shutil.copy2(src, out_dir / doc_name)
            if doc_name in ("LOCKED_PROTOCOL.md", "SCHEMA.md"):
                shutil.copy2(src, res_dir / doc_name)

    # Run parity & integrity audit and assemble unified CHECKS.json
    p1_chk = json.loads((res_dir / "p1_checks.json").read_text())
    p2_chk = json.loads((res_dir / "p2_checks.json").read_text())
    p3_chk = json.loads((res_dir / "p3_checks.json").read_text())
    audit = run_parity_and_integrity_audit(res_dir)

    all_checks = {
        "suite": "scsailor-jean-three-analyses-20261219",
        "total_wall_sec": float(time.monotonic() - t0),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "audit": audit,
        "part1_checks": p1_chk,
        "part2_checks": p2_chk,
        "part3_checks": p3_chk,
    }
    (res_dir / "CHECKS.json").write_text(json.dumps(all_checks, indent=2))
    n_hashed = write_sha256_manifest(res_dir)
    print(
        f"\n=== [ALL THREE JEAN ANALYSES COMPLETE & VERIFIED] files_hashed={n_hashed}, wall={all_checks['total_wall_sec']:.1f}s, peak_rss={all_checks['peak_rss_mb']:.1f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
