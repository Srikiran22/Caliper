"""Feature importance extraction, parent grouping, and hyperparameter capture."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from workbench.config.logging import get_logger

logger = get_logger("ML")


def _clean_feature_names(
    pipe: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[str]:
    """Extract encoded feature names from the fitted ColumnTransformer without prefixes."""
    preprocessor = pipe.named_steps.get("preprocessor")
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        try:
            raw_names = preprocessor.get_feature_names_out().tolist()
            prefixes = tuple(f"{name}__" for name, _, _ in getattr(preprocessor, "transformers", [])) or (
                "num__",
                "cat__",
            )
            cleaned: list[str] = []
            for name in raw_names:
                for pfx in prefixes:
                    if name.startswith(pfx):
                        cleaned.append(name[len(pfx) :])
                        break
                else:
                    match = re.match(r"^[a-zA-Z0-9]+__", name)
                    cleaned.append(name[len(match.group(0)) :] if match else name)
            return cleaned
        except Exception:
            pass

    feat_names: list[str] = []
    if numeric_features:
        feat_names.extend(numeric_features)
    if categorical_features and preprocessor is not None:
        cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        if hasattr(cat_encoder, "get_feature_names_out"):
            feat_names.extend(cat_encoder.get_feature_names_out(categorical_features).tolist())
        else:
            feat_names.extend(cat_encoder.get_feature_names(categorical_features).tolist())
    return feat_names


def _group_importances_by_parent(
    raw_fi: dict[str, float],
    feat_names: list[str],
    preprocessor: Any,
    categorical_features: list[str],
    feature_cols: list[str],
) -> dict[str, float]:
    """Sum encoded feature importances back to their originating input column."""
    grouped_fi: dict[str, float] = {}
    feature_idx_to_parent: dict[int, str] = {}
    curr_idx = 0
    if preprocessor is not None and hasattr(preprocessor, "transformers_"):
        for name, trans, cols in preprocessor.transformers_:
            if name == "num":
                for col in cols:
                    feature_idx_to_parent[curr_idx] = col
                    curr_idx += 1
            elif name == "cat":
                cat_enc = trans.named_steps.get("encoder") if hasattr(trans, "named_steps") else None
                if cat_enc is not None and hasattr(cat_enc, "categories_"):
                    for col, cats in zip(cols, cat_enc.categories_):
                        for _ in cats:
                            feature_idx_to_parent[curr_idx] = col
                            curr_idx += 1
                else:
                    for col in cols:
                        feature_idx_to_parent[curr_idx] = col
                        curr_idx += 1

    if len(feature_idx_to_parent) == len(feat_names):
        for idx, name in enumerate(feat_names):
            parent = feature_idx_to_parent.get(idx, name)
            grouped_fi[parent] = grouped_fi.get(parent, 0.0) + float(raw_fi.get(name, 0.0))
    else:
        sorted_cat_features = sorted(categorical_features, key=len, reverse=True)
        for name, imp in raw_fi.items():
            parent = name
            if name not in feature_cols:
                for orig in sorted_cat_features:
                    if name.startswith(f"{orig}_") or name == orig:
                        parent = orig
                        break
            grouped_fi[parent] = grouped_fi.get(parent, 0.0) + float(imp)
    return dict(sorted(grouped_fi.items(), key=lambda x: x[1], reverse=True)[:15])


def extract_feature_importances(
    pipe: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
    feature_cols: list[str],
    problem_type: str | None,
) -> dict[str, Any]:
    """Best-effort extraction of top-15 raw and parent-grouped feature importances."""
    try:
        estimator = pipe.named_steps.get("classifier") or pipe.named_steps.get("regressor")
        preprocessor = pipe.named_steps.get("preprocessor")
        feat_names = _clean_feature_names(pipe, numeric_features, categorical_features)

        raw_fi: dict[str, float] = {}
        importance_type = "Feature Importance"
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            if len(feat_names) == len(importances):
                raw_fi = dict(zip(feat_names, importances))
                importance_type = (
                    "Mean Decrease in Impurity (Gini Feature Importance)"
                    if problem_type == "Classification"
                    else "Mean Decrease in Impurity (Variance Reduction Feature Importance)"
                )
            else:
                logger.warning(
                    "feature importance length mismatch: %d names vs %d importances",
                    len(feat_names),
                    len(importances),
                )
        elif hasattr(estimator, "coef_"):
            coef = np.abs(estimator.coef_)
            if coef.ndim > 1:
                coef = np.mean(coef, axis=0)
            if len(feat_names) == len(coef):
                raw_fi = dict(zip(feat_names, coef))
                importance_type = "Absolute Standardized Coefficient Magnitude (|β|)"
            else:
                logger.warning(
                    "feature coef length mismatch: %d names vs %d coefs",
                    len(feat_names),
                    len(coef),
                )

        if not raw_fi:
            return {
                "importance_type": importance_type,
                "feature_importances": {},
                "grouped_feature_importances": {},
            }

        return {
            "importance_type": importance_type,
            "feature_importances": dict(sorted(raw_fi.items(), key=lambda x: x[1], reverse=True)[:15]),
            "grouped_feature_importances": _group_importances_by_parent(
                raw_fi, feat_names, preprocessor, categorical_features, feature_cols
            ),
        }
    except Exception as error:
        logger.warning("feature importance extraction failed: %s: %s", type(error).__name__, error)
        return {"feature_importances": {}, "grouped_feature_importances": {}}


def extract_hyperparameters(pipe: Pipeline) -> dict[str, Any]:
    """Return scalar hyperparameter values from the fitted estimator."""
    try:
        estimator = pipe.named_steps.get("classifier") or pipe.named_steps.get("regressor")
        if estimator is not None and hasattr(estimator, "get_params"):
            return {
                k: v
                for k, v in estimator.get_params().items()
                if isinstance(v, (int, float, str, bool)) or v is None
            }
    except Exception:
        pass
    return {}
