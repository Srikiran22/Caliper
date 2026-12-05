"""Policy configuration loader (`caliper.toml`) for Caliper validation gates."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

_ALLOWED_SECTIONS = frozenset({"audit", "features", "evaluation", "drift", "release"})
_ALLOWED_AUDIT_KEYS = frozenset(
    {
        "max_duplicate_overlap_rate",
        "max_conflicting_label_rows",
        "max_shared_groups",
        "max_future_leak_rows",
        "min_time_gap",
        "promote_warnings",
        "max_null_rate",
        "allow_boundary_ties",
    }
)
_ALLOWED_FEATURES_KEYS = frozenset({"forbidden_columns", "exclude_cols"})
_ALLOWED_RELEASE_KEYS = frozenset(
    {
        "required_checks",
        "require_signature",
        "fail_on_warning",
        "inconclusive_exit_code",
    }
)
_ALLOWED_DRIFT_KEYS = frozenset(
    {
        "max_unseen_category_rate",
        "max_tvd",
        "max_wasserstein_iqr",
        "max_missingness_shift",
        "fdr_alpha",
        "min_samples_for_significance",
        "fail_on_drift",
        "critical_features",
        "max_sample_rows",
    }
)
_ALLOWED_EVALUATION_KEYS = frozenset(
    {
        "metric",
        "min_holdout_f1",
        "min_holdout_metric",
        "max_holdout_rmse",
        "max_holdout_mae",
        "min_holdout_r2",
        "max_ece",
        "calibration_method",
        "calibration_binning",
        "calibration_bins",
        "min_calibration_positives",
        "max_worst_slice_gap",
        "min_slice_rows",
        "min_slice_fraction",
        "max_slices",
        "slice_cols",
        "slice_metric",
        "slice_bootstrap_samples",
        "min_lift_over_baseline",
        "threshold_metric",
        "positive_class",
    }
)
_ALLOWED_EVAL_METRICS = frozenset({"f1", "f1_macro", "accuracy", "roc_auc", "pr_auc", "mcc", "rmse", "mae", "r2"})
_ALLOWED_CALIBRATION_METHODS = frozenset({"sigmoid", "isotonic", "none"})
_ALLOWED_CALIBRATION_BINNINGS = frozenset({"uniform", "quantile"})
_ALLOWED_SLICE_METRICS = frozenset({"accuracy", "f1", "f1_macro", "recall", "precision", "balanced_accuracy"})
_ALLOWED_THRESHOLD_METRICS = frozenset({"f1", "f1_macro", "mcc", "youden"})


def parse_min_time_gap(value: Any) -> pd.Timedelta | float | None:
    """Validate and parse a policy/CLI duration or numeric embargo gap."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("audit.min_time_gap cannot be a boolean.")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"audit.min_time_gap must be finite and >= 0; got {value!r}")
        return fval
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("audit.min_time_gap cannot be an empty string.")
        import pandas as pd

        try:
            # Normalize lowercase day tokens (e.g. "7d" -> "7D") for Pandas 4+ compatibility.
            normalized = re.sub(r"(?<=\d)\s*d(?=\s|$)", "D", text)
            td = pd.Timedelta(normalized)
        except ValueError as exc:
            raise ValueError(f"Invalid duration string for audit.min_time_gap: {value!r}") from exc
        if pd.isna(td) or td < pd.Timedelta(0):
            raise ValueError(f"audit.min_time_gap must be >= 0; got {value!r}")
        return td
    raise ValueError(f"audit.min_time_gap must be a duration string or number; got {value!r}")


def _validate_str_tuple(raw: Any, name: str) -> tuple[str, ...]:
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a list of non-empty strings.")
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings; got {item!r}")
        items.append(item.strip())
    return tuple(dict.fromkeys(items))


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float; got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if min_value is not None and (fval <= min_value if exclusive_min else fval < min_value):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {op} {min_value}; got {value!r}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}; got {value!r}")
    return fval


def _validate_int_min(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}; got {value!r}")
    return int(value)


@dataclass(frozen=True)
class AuditPolicy:
    """Thresholds and feature contracts enforced by ``caliper audit`` and :func:`caliper.audit`.

    Attributes:
        max_duplicate_overlap_rate: Maximum fraction of test rows in ``[0.0, 1.0]`` permitted to
            match canonical training feature hashes.
        max_conflicting_label_rows: Maximum identical feature rows allowed to carry differing targets
            (``None`` emits ``WARN`` instead of failing).
        max_shared_groups: Maximum entity identifiers allowed in both train and test (or across folds).
        max_future_leak_rows: Maximum training rows allowed at or past the earliest test timestamp.
        min_time_gap: Required embargo gap between training end and test start (e.g. ``"7d"``,
            ``"24h"``, or numeric units).
        promote_warnings: Check IDs (e.g. ``("target_proxy",)``) promoted from ``WARN`` to ``FAIL``.
        max_null_rate: Null rate in ``[0.0, 1.0]`` above which group/time checks report insufficient evidence.
        allow_boundary_ties: Whether training timestamps equal to test start are permitted when ``min_time_gap`` is unset.
        forbidden_columns: Column names prohibited from feature matrices across audit, evaluation, and drift.

    Raises:
        ValueError: If any field violates numeric bounds or ``min_time_gap`` fails parsing.
    """

    max_duplicate_overlap_rate: float = 0.0
    max_conflicting_label_rows: int | None = None
    max_shared_groups: int = 0
    max_future_leak_rows: int = 0
    min_time_gap: str | float | int | None = None
    promote_warnings: tuple[str, ...] = ()
    max_null_rate: float = 0.50
    allow_boundary_ties: bool = False
    forbidden_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_duplicate_overlap_rate, bool)
            or not isinstance(self.max_duplicate_overlap_rate, (int, float))
            or not math.isfinite(float(self.max_duplicate_overlap_rate))
            or not (0.0 <= float(self.max_duplicate_overlap_rate) <= 1.0)
        ):
            raise ValueError("audit.max_duplicate_overlap_rate must be a finite float in [0.0, 1.0].")
        if self.max_conflicting_label_rows is not None and (
            isinstance(self.max_conflicting_label_rows, bool)
            or not isinstance(self.max_conflicting_label_rows, int)
            or self.max_conflicting_label_rows < 0
        ):
            raise ValueError("audit.max_conflicting_label_rows must be a non-negative integer or null.")
        if (
            isinstance(self.max_shared_groups, bool)
            or not isinstance(self.max_shared_groups, int)
            or self.max_shared_groups < 0
        ):
            raise ValueError("audit.max_shared_groups must be a non-negative integer.")
        if (
            isinstance(self.max_future_leak_rows, bool)
            or not isinstance(self.max_future_leak_rows, int)
            or self.max_future_leak_rows < 0
        ):
            raise ValueError("audit.max_future_leak_rows must be a non-negative integer.")
        if (
            isinstance(self.max_null_rate, bool)
            or not isinstance(self.max_null_rate, (int, float))
            or not math.isfinite(float(self.max_null_rate))
            or not (0.0 <= float(self.max_null_rate) <= 1.0)
        ):
            raise ValueError("audit.max_null_rate must be a finite float in [0.0, 1.0].")
        if not isinstance(self.allow_boundary_ties, bool):
            raise ValueError("audit.allow_boundary_ties must be a boolean.")
        parse_min_time_gap(self.min_time_gap)
        object.__setattr__(self, "max_duplicate_overlap_rate", float(self.max_duplicate_overlap_rate))
        object.__setattr__(self, "max_null_rate", float(self.max_null_rate))
        object.__setattr__(self, "promote_warnings", tuple(self.promote_warnings))
        object.__setattr__(self, "forbidden_columns", tuple(self.forbidden_columns))


@dataclass(frozen=True)
class EvaluationPolicy:
    """Thresholds and cross-fitting settings enforced by ``caliper evaluate`` and ``caliper compare-splits``.

    Attributes:
        metric: Primary evaluation metric (classification or regression). Defaults to ``f1_macro`` or ``rmse``.
        min_holdout_f1: Optional minimum weighted F1 on the untouched holdout split.
        min_holdout_metric: Optional generic lower bound enforced on ``metric``.
        max_holdout_rmse: Optional upper bound for regression holdout RMSE.
        max_holdout_mae: Optional upper bound for regression holdout MAE.
        min_holdout_r2: Optional lower bound for regression holdout R^2.
        max_ece: Maximum tolerated Expected Calibration Error (ECE) on binary probabilities.
        calibration_method: Cross-fitted probability calibration mode (``"sigmoid"``, ``"isotonic"``, or ``"none"``).
        calibration_binning: Binning scheme for primary ECE (``"uniform"`` or equal-mass ``"quantile"``).
        calibration_bins: Number of bins used to compute calibration error curves.
        min_calibration_positives: Minimum training positives per fold required before skipping calibration.
        max_worst_slice_gap: Maximum tolerated holdout performance deficit before triggering when CI excludes 0.
        min_slice_rows: Minimum row support for a cohort slice to be evaluated.
        min_slice_fraction: Minimum fraction of holdout rows required per slice.
        max_slices: Upper cap on candidate depth <= 2 slices evaluated.
        slice_cols: Priority columns included during slice discovery.
        slice_metric: Explicit classification slice metric (e.g. ``"balanced_accuracy"``, ``"recall"``).
        slice_bootstrap_samples: Number of bootstrap resamples for worst-slice confidence intervals.
        min_lift_over_baseline: Minimum required holdout improvement over ``DummyClassifier`` / ``DummyRegressor``.
        threshold_metric: Out-of-fold objective maximized when freezing binary probability thresholds.
        positive_class: Explicit positive class label for binary classification.

    Raises:
        ValueError: If metric names, binning/calibration modes, or numeric bounds are invalid.
    """

    metric: str | None = None
    min_holdout_f1: float | None = None
    min_holdout_metric: float | None = None
    max_holdout_rmse: float | None = None
    max_holdout_mae: float | None = None
    min_holdout_r2: float | None = None
    max_ece: float = 0.08
    calibration_method: str = "sigmoid"
    calibration_binning: str = "uniform"
    calibration_bins: int = 10
    min_calibration_positives: int = 50
    max_worst_slice_gap: float = 0.15
    min_slice_rows: int = 50
    min_slice_fraction: float = 0.01
    max_slices: int = 20
    slice_cols: tuple[str, ...] = ()
    slice_metric: str | None = None
    slice_bootstrap_samples: int = 200
    min_lift_over_baseline: float = 0.0
    threshold_metric: str = "f1"
    positive_class: str | int | None = None

    def __post_init__(self) -> None:
        if self.metric is not None:
            if not isinstance(self.metric, str) or self.metric.strip() not in _ALLOWED_EVAL_METRICS:
                allowed = ", ".join(sorted(_ALLOWED_EVAL_METRICS))
                raise ValueError(f"evaluation.metric must be one of {allowed}; got {self.metric!r}")
            object.__setattr__(self, "metric", self.metric.strip())
        if self.min_holdout_f1 is not None:
            object.__setattr__(
                self,
                "min_holdout_f1",
                _validate_finite_float(self.min_holdout_f1, "evaluation.min_holdout_f1", min_value=0.0, max_value=1.0),
            )
        if self.min_holdout_metric is not None:
            object.__setattr__(
                self,
                "min_holdout_metric",
                _validate_finite_float(self.min_holdout_metric, "evaluation.min_holdout_metric"),
            )
        if self.max_holdout_rmse is not None:
            object.__setattr__(
                self,
                "max_holdout_rmse",
                _validate_finite_float(self.max_holdout_rmse, "evaluation.max_holdout_rmse", min_value=0.0),
            )
        if self.max_holdout_mae is not None:
            object.__setattr__(
                self,
                "max_holdout_mae",
                _validate_finite_float(self.max_holdout_mae, "evaluation.max_holdout_mae", min_value=0.0),
            )
        if self.min_holdout_r2 is not None:
            object.__setattr__(
                self,
                "min_holdout_r2",
                _validate_finite_float(self.min_holdout_r2, "evaluation.min_holdout_r2", max_value=1.0),
            )
        object.__setattr__(
            self,
            "max_ece",
            _validate_finite_float(self.max_ece, "evaluation.max_ece", min_value=0.0, max_value=1.0),
        )
        if (
            not isinstance(self.calibration_method, str)
            or self.calibration_method.strip() not in _ALLOWED_CALIBRATION_METHODS
        ):
            raise ValueError(
                "evaluation.calibration_method must be one of 'sigmoid', 'isotonic', 'none'; "
                f"got {self.calibration_method!r}"
            )
        object.__setattr__(self, "calibration_method", self.calibration_method.strip())
        if (
            not isinstance(self.calibration_binning, str)
            or self.calibration_binning.strip() not in _ALLOWED_CALIBRATION_BINNINGS
        ):
            raise ValueError(
                f"evaluation.calibration_binning must be one of 'uniform', 'quantile'; got {self.calibration_binning!r}"
            )
        object.__setattr__(self, "calibration_binning", self.calibration_binning.strip())
        object.__setattr__(
            self,
            "calibration_bins",
            _validate_int_min(self.calibration_bins, "evaluation.calibration_bins", min_value=2),
        )
        object.__setattr__(
            self,
            "min_calibration_positives",
            _validate_int_min(self.min_calibration_positives, "evaluation.min_calibration_positives", min_value=1),
        )
        object.__setattr__(
            self,
            "max_worst_slice_gap",
            _validate_finite_float(self.max_worst_slice_gap, "evaluation.max_worst_slice_gap", min_value=0.0),
        )
        object.__setattr__(
            self,
            "min_slice_rows",
            _validate_int_min(self.min_slice_rows, "evaluation.min_slice_rows", min_value=5),
        )
        object.__setattr__(
            self,
            "min_slice_fraction",
            _validate_finite_float(
                self.min_slice_fraction,
                "evaluation.min_slice_fraction",
                min_value=0.0,
                max_value=1.0,
                exclusive_min=True,
            ),
        )
        object.__setattr__(
            self,
            "max_slices",
            _validate_int_min(self.max_slices, "evaluation.max_slices", min_value=1),
        )
        object.__setattr__(self, "slice_cols", tuple(self.slice_cols))
        if self.slice_metric is not None:
            if not isinstance(self.slice_metric, str) or self.slice_metric.strip() not in _ALLOWED_SLICE_METRICS:
                allowed_sm = ", ".join(sorted(_ALLOWED_SLICE_METRICS))
                raise ValueError(f"evaluation.slice_metric must be one of {allowed_sm}; got {self.slice_metric!r}")
            object.__setattr__(self, "slice_metric", self.slice_metric.strip())
        object.__setattr__(
            self,
            "slice_bootstrap_samples",
            _validate_int_min(self.slice_bootstrap_samples, "evaluation.slice_bootstrap_samples", min_value=20),
        )
        object.__setattr__(
            self,
            "min_lift_over_baseline",
            _validate_finite_float(self.min_lift_over_baseline, "evaluation.min_lift_over_baseline", min_value=-1.0),
        )
        if (
            not isinstance(self.threshold_metric, str)
            or self.threshold_metric.strip() not in _ALLOWED_THRESHOLD_METRICS
        ):
            allowed_tm = ", ".join(sorted(_ALLOWED_THRESHOLD_METRICS))
            raise ValueError(f"evaluation.threshold_metric must be one of {allowed_tm}; got {self.threshold_metric!r}")
        object.__setattr__(self, "threshold_metric", self.threshold_metric.strip())
        if self.positive_class is not None and (
            not isinstance(self.positive_class, (str, int)) or isinstance(self.positive_class, bool)
        ):
            raise ValueError(f"evaluation.positive_class must be a string, int, or null; got {self.positive_class!r}")


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds and statistical evidence rules enforced by ``caliper drift`` and :func:`caliper.run_drift`.

    Attributes:
        max_unseen_category_rate: Maximum fraction of current non-null values absent from reference categories.
        max_tvd: Maximum Total Variation Distance threshold in ``[0.0, 1.0]`` for categorical drift.
        max_wasserstein_iqr: Maximum reference-IQR-normalized Wasserstein-1 distance threshold.
        max_missingness_shift: Maximum absolute change in null fraction before flagging missingness drift.
        fdr_alpha: Benjamini-Hochberg false discovery rate level in ``(0.0, 1.0]`` for KS tests.
        min_samples_for_significance: Minimum non-null observations per split (``>= 10``) required for KS/TVD testing.
        fail_on_drift: Promote statistical/categorical drift warnings to ``FAIL`` globally.
        critical_features: Feature names whose drift or schema mismatch triggers ``FAIL`` directly.
        max_sample_rows: Deterministic row cap (``>= 50``) per split during drift analysis.

    Raises:
        ValueError: If thresholds or sample bounds fall outside valid ranges.
    """

    max_unseen_category_rate: float = 0.02
    max_tvd: float = 0.20
    max_wasserstein_iqr: float = 0.50
    max_missingness_shift: float = 0.10
    fdr_alpha: float = 0.05
    min_samples_for_significance: int = 30
    fail_on_drift: bool = False
    critical_features: tuple[str, ...] = ()
    max_sample_rows: int = 50_000

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_unseen_category_rate",
            _validate_finite_float(
                self.max_unseen_category_rate,
                "drift.max_unseen_category_rate",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "max_tvd",
            _validate_finite_float(self.max_tvd, "drift.max_tvd", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "max_wasserstein_iqr",
            _validate_finite_float(self.max_wasserstein_iqr, "drift.max_wasserstein_iqr", min_value=0.0),
        )
        object.__setattr__(
            self,
            "max_missingness_shift",
            _validate_finite_float(
                self.max_missingness_shift, "drift.max_missingness_shift", min_value=0.0, max_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "fdr_alpha",
            _validate_finite_float(self.fdr_alpha, "drift.fdr_alpha", min_value=0.0, max_value=1.0, exclusive_min=True),
        )
        object.__setattr__(
            self,
            "min_samples_for_significance",
            _validate_int_min(
                self.min_samples_for_significance,
                "drift.min_samples_for_significance",
                min_value=10,
            ),
        )
        if not isinstance(self.fail_on_drift, bool):
            raise ValueError(f"drift.fail_on_drift must be a boolean; got {self.fail_on_drift!r}")
        object.__setattr__(self, "critical_features", tuple(self.critical_features))
        object.__setattr__(
            self,
            "max_sample_rows",
            _validate_int_min(self.max_sample_rows, "drift.max_sample_rows", min_value=50),
        )


@dataclass(frozen=True)
class ReleasePolicy:
    """Release-gate rules enforced by ``caliper release check`` and :func:`caliper.release_check`.

    Attributes:
        required_checks: Check IDs that must pass (neither missing, ``SKIPPED``, nor ``ERROR``) to approve.
        require_signature: Require a valid Ed25519 ``manifest.sig`` verified against a pinned keyring.
        fail_on_warning: Treat any non-passing ``WARN`` check inside bundle evidence as ``REJECTED``.
        inconclusive_exit_code: Process exit code emitted for ``INCONCLUSIVE`` decisions (``0``, ``1``, or ``4``).

    Raises:
        ValueError: If boolean flags or ``inconclusive_exit_code`` are invalid.
    """

    required_checks: tuple[str, ...] = (
        "group_leakage",
        "exact_duplicate_overlap",
        "calibration",
        "artifact_signature",
    )
    require_signature: bool = True
    fail_on_warning: bool = False
    inconclusive_exit_code: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_checks", tuple(self.required_checks))
        if not isinstance(self.require_signature, bool):
            raise ValueError(f"release.require_signature must be a boolean; got {self.require_signature!r}")
        if not isinstance(self.fail_on_warning, bool):
            raise ValueError(f"release.fail_on_warning must be a boolean; got {self.fail_on_warning!r}")
        if (
            isinstance(self.inconclusive_exit_code, bool)
            or not isinstance(self.inconclusive_exit_code, int)
            or self.inconclusive_exit_code not in {0, 1, 4}
        ):
            raise ValueError(f"release.inconclusive_exit_code must be 0, 1, or 4; got {self.inconclusive_exit_code!r}")


def resolve_policy_path(explicit_path: Path | None) -> Path | None:
    """Return explicit policy path, or auto-discovered ./caliper.toml if present."""
    if explicit_path is not None:
        return explicit_path
    default_path = Path("caliper.toml")
    return default_path if default_path.is_file() else None


def _validate_section_table(
    raw: dict[str, Any],
    section_name: str,
    allowed_keys: frozenset[str],
    path: Path,
) -> dict[str, Any]:
    section = raw.get(section_name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Policy section [{section_name}] in {path} must be a table.")
    unknown_keys = sorted(set(section) - allowed_keys)
    if unknown_keys:
        raise ValueError(f"Unknown key(s) in [{section_name}] of {path}: {', '.join(unknown_keys)}")
    return section


def _parse_policy_toml(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Policy file not found: {path}")

    try:
        raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in policy file {path}: {exc}") from exc

    unknown_sections = sorted(set(raw) - _ALLOWED_SECTIONS)
    if unknown_sections:
        raise ValueError(f"Unknown section(s) in {path}: {', '.join(unknown_sections)}")

    return {
        "audit": _validate_section_table(raw, "audit", _ALLOWED_AUDIT_KEYS, path),
        "features": _validate_section_table(raw, "features", _ALLOWED_FEATURES_KEYS, path),
        "evaluation": _validate_section_table(raw, "evaluation", _ALLOWED_EVALUATION_KEYS, path),
        "drift": _validate_section_table(raw, "drift", _ALLOWED_DRIFT_KEYS, path),
        "release": _validate_section_table(raw, "release", _ALLOWED_RELEASE_KEYS, path),
    }


def load_policy(path: Path | None = None) -> AuditPolicy:
    """Load and validate an AuditPolicy from a TOML file, or return defaults."""
    if path is None:
        return AuditPolicy()
    sections = _parse_policy_toml(path)
    audit_section = sections["audit"]
    features_section = sections["features"]

    promote_raw = audit_section.get("promote_warnings", [])
    promote_warnings = _validate_str_tuple(promote_raw, "audit.promote_warnings")

    forbidden_raw = features_section.get("forbidden_columns", [])
    exclude_raw = features_section.get("exclude_cols", [])
    forbidden_columns = _validate_str_tuple(forbidden_raw, "features.forbidden_columns")
    extra_excluded = _validate_str_tuple(exclude_raw, "features.exclude_cols")
    merged_forbidden = tuple(dict.fromkeys([*forbidden_columns, *extra_excluded]))

    return AuditPolicy(
        max_duplicate_overlap_rate=audit_section.get("max_duplicate_overlap_rate", 0.0),
        max_conflicting_label_rows=audit_section.get("max_conflicting_label_rows", None),
        max_shared_groups=audit_section.get("max_shared_groups", 0),
        max_future_leak_rows=audit_section.get("max_future_leak_rows", 0),
        min_time_gap=audit_section.get("min_time_gap", None),
        promote_warnings=promote_warnings,
        max_null_rate=audit_section.get("max_null_rate", 0.50),
        allow_boundary_ties=audit_section.get("allow_boundary_ties", False),
        forbidden_columns=merged_forbidden,
    )


def load_evaluation_policy(path: Path | None = None) -> EvaluationPolicy:
    """Load and validate an EvaluationPolicy from a TOML file, or return defaults."""
    if path is None:
        return EvaluationPolicy()
    eval_section = _parse_policy_toml(path)["evaluation"]
    slice_cols_raw = eval_section.get("slice_cols", [])
    slice_cols = _validate_str_tuple(slice_cols_raw, "evaluation.slice_cols")

    return EvaluationPolicy(
        metric=eval_section.get("metric", None),
        min_holdout_f1=eval_section.get("min_holdout_f1", None),
        min_holdout_metric=eval_section.get("min_holdout_metric", None),
        max_holdout_rmse=eval_section.get("max_holdout_rmse", None),
        max_holdout_mae=eval_section.get("max_holdout_mae", None),
        min_holdout_r2=eval_section.get("min_holdout_r2", None),
        max_ece=eval_section.get("max_ece", 0.08),
        calibration_method=eval_section.get("calibration_method", "sigmoid"),
        calibration_binning=eval_section.get("calibration_binning", "uniform"),
        calibration_bins=eval_section.get("calibration_bins", 10),
        min_calibration_positives=eval_section.get("min_calibration_positives", 50),
        max_worst_slice_gap=eval_section.get("max_worst_slice_gap", 0.15),
        min_slice_rows=eval_section.get("min_slice_rows", 50),
        min_slice_fraction=eval_section.get("min_slice_fraction", 0.01),
        max_slices=eval_section.get("max_slices", 20),
        slice_cols=slice_cols,
        slice_metric=eval_section.get("slice_metric", None),
        slice_bootstrap_samples=eval_section.get("slice_bootstrap_samples", 200),
        min_lift_over_baseline=eval_section.get("min_lift_over_baseline", 0.0),
        threshold_metric=eval_section.get("threshold_metric", "f1"),
        positive_class=eval_section.get("positive_class", None),
    )


def load_drift_policy(path: Path | None = None) -> DriftPolicy:
    """Load and validate a DriftPolicy from a TOML file, or return defaults."""
    if path is None:
        return DriftPolicy()
    drift_section = _parse_policy_toml(path)["drift"]
    critical_raw = drift_section.get("critical_features", [])
    critical_features = _validate_str_tuple(critical_raw, "drift.critical_features")

    return DriftPolicy(
        max_unseen_category_rate=drift_section.get("max_unseen_category_rate", 0.02),
        max_tvd=drift_section.get("max_tvd", 0.20),
        max_wasserstein_iqr=drift_section.get("max_wasserstein_iqr", 0.50),
        max_missingness_shift=drift_section.get("max_missingness_shift", 0.10),
        fdr_alpha=drift_section.get("fdr_alpha", 0.05),
        min_samples_for_significance=drift_section.get("min_samples_for_significance", 30),
        fail_on_drift=drift_section.get("fail_on_drift", False),
        critical_features=critical_features,
        max_sample_rows=drift_section.get("max_sample_rows", 50_000),
    )


def load_release_policy(path: Path | None = None) -> ReleasePolicy:
    """Load and validate a ReleasePolicy from a TOML file, or return defaults."""
    if path is None:
        return ReleasePolicy()
    rel_section = _parse_policy_toml(path)["release"]
    default_req = list(ReleasePolicy().required_checks)
    req_raw = rel_section.get("required_checks", default_req)
    req_checks = _validate_str_tuple(req_raw, "release.required_checks")

    return ReleasePolicy(
        required_checks=req_checks,
        require_signature=rel_section.get("require_signature", True),
        fail_on_warning=rel_section.get("fail_on_warning", False),
        inconclusive_exit_code=rel_section.get("inconclusive_exit_code", 1),
    )
