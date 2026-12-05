"""Distribution drift detection, reference profiles, and evidence-aware reporting."""

from __future__ import annotations

from caliper.drift.categorical import compute_tvd_and_novelty
from caliper.drift.numeric import (
    benjamini_hochberg_correction,
    compute_ks_against_profile,
    compute_ks_two_sample,
    compute_wasserstein_iqr,
    finite_numeric_array,
    is_numeric_series,
    numeric_iqr,
    numeric_mean,
    numeric_std,
)
from caliper.drift.profile import (
    DriftProfile,
    build_reference_profile,
    load_reference_profile,
    sample_frame_bounded,
    save_reference_profile,
)
from caliper.drift.runner import DriftReport, run_drift, schema_diff

__all__ = [
    "DriftProfile",
    "DriftReport",
    "benjamini_hochberg_correction",
    "build_reference_profile",
    "compute_ks_against_profile",
    "compute_ks_two_sample",
    "compute_tvd_and_novelty",
    "compute_wasserstein_iqr",
    "finite_numeric_array",
    "is_numeric_series",
    "load_reference_profile",
    "numeric_iqr",
    "numeric_mean",
    "numeric_std",
    "run_drift",
    "sample_frame_bounded",
    "save_reference_profile",
    "schema_diff",
]
