"""Policy configuration loader (`caliper.toml`) for Caliper validation gates."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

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


def _validate_float_fields(
    instance: Any,
    prefix: str,
    specs: tuple[tuple[str, float | None, float | None, bool, bool], ...],
) -> None:
    """Validate and store float dataclass fields from (attr, min, max, exclusive_min, allow_none) specs."""
    for attr, min_val, max_val, exclusive_min, allow_none in specs:
        val = getattr(instance, attr)
        if allow_none and val is None:
            continue
        validated = _validate_finite_float(
            val, f"{prefix}.{attr}", min_value=min_val, max_value=max_val, exclusive_min=exclusive_min
        )
        object.__setattr__(instance, attr, validated)


def _validate_int_fields(
    instance: Any,
    prefix: str,
    specs: tuple[tuple[str, int, bool], ...],
) -> None:
    """Validate and store integer dataclass fields from (attr, min_value, allow_none) specs."""
    for attr, min_val, allow_none in specs:
        val = getattr(instance, attr)
        if allow_none and val is None:
            continue
        object.__setattr__(instance, attr, _validate_int_min(val, f"{prefix}.{attr}", min_value=min_val))


def _validate_choice_fields(
    instance: Any,
    prefix: str,
    specs: tuple[tuple[str, frozenset[str], bool], ...],
) -> None:
    """Validate and strip string enum dataclass fields from (attr, allowed, allow_none) specs."""
    for attr, allowed, allow_none in specs:
        val = getattr(instance, attr)
        if allow_none and val is None:
            continue
        if not isinstance(val, str) or val.strip() not in allowed:
            raise ValueError(f"{prefix}.{attr} must be one of {', '.join(sorted(allowed))}; got {val!r}")
        object.__setattr__(instance, attr, val.strip())


@dataclass(frozen=True)
class AuditPolicy:
    """Thresholds and feature contracts enforced by ``caliper audit`` and :func:`caliper.audit`.

    Attributes:
        max_duplicate_overlap_rate: Maximum fraction of test rows in ``[0.0, 1.0]`` permitted to
            match canonical training feature hashes.
        max_conflicting_label_rows: Maximum identical feature rows allowed to carry differing targets
            (``None`` emits ``WARN`` instead of failing).
        max_shared_groups: Maximum combined leaked entity identifiers permitted (holdout-shared
            union cross-fold).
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
        _validate_float_fields(
            self,
            "audit",
            (
                ("max_duplicate_overlap_rate", 0.0, 1.0, False, False),
                ("max_null_rate", 0.0, 1.0, False, False),
            ),
        )
        _validate_int_fields(
            self,
            "audit",
            (
                ("max_conflicting_label_rows", 0, True),
                ("max_shared_groups", 0, False),
                ("max_future_leak_rows", 0, False),
            ),
        )
        if not isinstance(self.allow_boundary_ties, bool):
            raise ValueError("audit.allow_boundary_ties must be a boolean.")
        parse_min_time_gap(self.min_time_gap)
        object.__setattr__(self, "promote_warnings", tuple(self.promote_warnings))
        object.__setattr__(self, "forbidden_columns", tuple(self.forbidden_columns))


@dataclass(frozen=True)
class EvaluationPolicy:
    """Thresholds and cross-fitting settings enforced by ``caliper evaluate`` and ``caliper compare-splits``.

    Attributes:
        metric: Primary evaluation metric (classification or regression). Defaults to ``f1_macro`` or ``rmse``.
        min_holdout_f1: Optional minimum positive-class (binary) or macro (multiclass) F1 on the untouched holdout split.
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
        _validate_choice_fields(
            self,
            "evaluation",
            (
                ("metric", _ALLOWED_EVAL_METRICS, True),
                ("calibration_method", _ALLOWED_CALIBRATION_METHODS, False),
                ("calibration_binning", _ALLOWED_CALIBRATION_BINNINGS, False),
                ("slice_metric", _ALLOWED_SLICE_METRICS, True),
                ("threshold_metric", _ALLOWED_THRESHOLD_METRICS, False),
            ),
        )
        _validate_float_fields(
            self,
            "evaluation",
            (
                ("min_holdout_f1", 0.0, 1.0, False, True),
                ("min_holdout_metric", None, None, False, True),
                ("max_holdout_rmse", 0.0, None, False, True),
                ("max_holdout_mae", 0.0, None, False, True),
                ("min_holdout_r2", None, 1.0, False, True),
                ("max_ece", 0.0, 1.0, False, False),
                ("max_worst_slice_gap", 0.0, None, False, False),
                ("min_slice_fraction", 0.0, 1.0, True, False),
                ("min_lift_over_baseline", -1.0, None, False, False),
            ),
        )
        _validate_int_fields(
            self,
            "evaluation",
            (
                ("calibration_bins", 2, False),
                ("min_calibration_positives", 1, False),
                ("min_slice_rows", 5, False),
                ("max_slices", 1, False),
                ("slice_bootstrap_samples", 20, False),
            ),
        )
        object.__setattr__(self, "slice_cols", tuple(self.slice_cols))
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
        _validate_float_fields(
            self,
            "drift",
            (
                ("max_unseen_category_rate", 0.0, 1.0, False, False),
                ("max_tvd", 0.0, 1.0, False, False),
                ("max_wasserstein_iqr", 0.0, None, False, False),
                ("max_missingness_shift", 0.0, 1.0, False, False),
                ("fdr_alpha", 0.0, 1.0, True, False),
            ),
        )
        _validate_int_fields(
            self,
            "drift",
            (
                ("min_samples_for_significance", 10, False),
                ("max_sample_rows", 50, False),
            ),
        )
        if not isinstance(self.fail_on_drift, bool):
            raise ValueError(f"drift.fail_on_drift must be a boolean; got {self.fail_on_drift!r}")
        object.__setattr__(self, "critical_features", tuple(self.critical_features))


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
    path = resolve_policy_path(path)
    if path is None:
        return AuditPolicy()
    sections = _parse_policy_toml(path)
    audit_section = dict(sections["audit"])
    features_section = sections["features"]

    if "promote_warnings" in audit_section:
        audit_section["promote_warnings"] = _validate_str_tuple(
            audit_section["promote_warnings"], "audit.promote_warnings"
        )

    forbidden_columns = _validate_str_tuple(features_section.get("forbidden_columns", []), "features.forbidden_columns")
    extra_excluded = _validate_str_tuple(features_section.get("exclude_cols", []), "features.exclude_cols")
    merged_forbidden = tuple(dict.fromkeys([*forbidden_columns, *extra_excluded]))
    return AuditPolicy(**audit_section, forbidden_columns=merged_forbidden)


def load_evaluation_policy(path: Path | None = None) -> EvaluationPolicy:
    """Load and validate an EvaluationPolicy from a TOML file, or return defaults."""
    path = resolve_policy_path(path)
    if path is None:
        return EvaluationPolicy()
    eval_section = dict(_parse_policy_toml(path)["evaluation"])
    if "slice_cols" in eval_section:
        eval_section["slice_cols"] = _validate_str_tuple(eval_section["slice_cols"], "evaluation.slice_cols")
    return EvaluationPolicy(**eval_section)


def load_drift_policy(path: Path | None = None) -> DriftPolicy:
    """Load and validate a DriftPolicy from a TOML file, or return defaults."""
    path = resolve_policy_path(path)
    if path is None:
        return DriftPolicy()
    drift_section = dict(_parse_policy_toml(path)["drift"])
    if "critical_features" in drift_section:
        drift_section["critical_features"] = _validate_str_tuple(
            drift_section["critical_features"], "drift.critical_features"
        )
    return DriftPolicy(**drift_section)


def load_release_policy(path: Path | None = None) -> ReleasePolicy:
    """Load and validate a ReleasePolicy from a TOML file, or return defaults."""
    path = resolve_policy_path(path)
    if path is None:
        return ReleasePolicy()
    rel_section = dict(_parse_policy_toml(path)["release"])
    if "required_checks" in rel_section:
        rel_section["required_checks"] = _validate_str_tuple(rel_section["required_checks"], "release.required_checks")
    return ReleasePolicy(**rel_section)


_PolicyT = TypeVar("_PolicyT")


def resolve_policy_with_forbidden(
    policy: _PolicyT | Path | str | None,
    policy_cls: type[_PolicyT],
    loader: Callable[[Path | None], _PolicyT],
) -> tuple[_PolicyT, Path | None, tuple[str, ...]]:
    """Resolve an explicit policy object or TOML path along with ``[features].forbidden_columns``."""
    if isinstance(policy, policy_cls):
        return policy, None, ()
    policy_path = resolve_policy_path(Path(policy) if isinstance(policy, (str, Path)) else None)
    resolved = loader(policy_path)
    forbidden = load_policy(policy_path).forbidden_columns if policy_path is not None else ()
    return resolved, policy_path, forbidden
