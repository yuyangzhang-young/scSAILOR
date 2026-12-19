"""Automated integrity tests for the frozen unified estimator and post-hoc upgrade bundle."""
from __future__ import annotations

import ast
from pathlib import Path

from reproduce.posthoc_upgrade import verify_frozen_estimator as VFE


REPO_ROOT = Path(__file__).resolve().parents[2]
POSTHOC_DIR = REPO_ROOT / "reproduce/posthoc_upgrade"


def test_frozen_estimator_fingerprint_and_defaults() -> None:
    info = VFE.verify_module_fingerprint_and_defaults()
    assert info["sha256"] == VFE.EXPECTED_UNIFIED_OFFSET_SHA256
    assert info["defaults_verified"] is True
    assert info["lam_grid_len"] == 38


def test_bundled_results_manifests_and_zero_private_leaks() -> None:
    info = VFE.verify_bundled_results(POSTHOC_DIR)
    assert info["checks_json_verified"] is True
    assert info["private_leaks"] == 0
    assert info["manifests_verified"]["followup_tasks12"] >= 24
    assert info["manifests_verified"]["step_further"] >= 46
    assert info["manifests_verified"]["jean_three_analyses"] >= 50
    assert info["manifests_verified"]["plot_source_data"] >= 7
    assert info["manifests_verified"]["ctrl_size_long"] >= 5


def test_synthetic_determinism_and_small_sample_guard() -> None:
    info = VFE.verify_synthetic_determinism()
    assert info["synthetic_determinism_max_diff"] == 0.0
    assert info["small_sample_guard_verified"] is True


def test_public_reproduction_scripts_compile_and_are_clean() -> None:
    scripts_dir = POSTHOC_DIR / "scripts"
    py_files = sorted(scripts_dir.glob("*.py"))
    assert len(py_files) == 12
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=p.name)
        assert VFE.FORBIDDEN_RE.search(src) is None, f"Private pattern found in {p.name}"
