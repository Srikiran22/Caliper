"""Workbench dataset ingestion, quality, cleaning, EDA, feature engineering, and drift helpers."""

from __future__ import annotations

from workbench.data.batch import merge_frames
from workbench.data.drift import (
    COMPARE_MAX_ANALYSIS_ROWS,
    MEAN_DRIFT_PCT,
    MISSINGNESS_DRIFT_PCT,
    _is_numeric_series,
    _numeric_mean,
    _numeric_std,
    benjamini_hochberg_correction,
    column_drift_rows,
    schema_diff,
)
from workbench.data.eda import (
    calculate_anova,
    calculate_vif,
    compute_outlier_summary,
    detect_tukey_outliers,
)
from workbench.data.feature_engineering import (
    compute_mutual_information,
    create_interaction_feature,
    encode_features,
    scale_features,
    transform_power,
)
from workbench.data.markup import (
    _DTD_BYTE_PATTERNS,
    MAX_TEXT_EXTRACT_CHARS,
    MAX_XML_DEPTH,
    _detect_xml_encoding,
    _flatten_xml_element,
    _HTMLTableParser,
    _read_html_from_buffer,
    _read_xml_from_buffer,
    _reject_dtd,
    _TranscodingStream,
)
from workbench.data.preprocessing import drop_missing_values, fill_missing_values, remove_duplicates
from workbench.data.quality import hygiene_index, hygiene_metrics, quality_index, quality_metrics
from workbench.data.readers import (
    _ROW_COUNT_CACHE,
    MAX_PDF_EXTRACT_CHARS,
    MAX_PDF_PAGES,
    _read_pdf_from_buffer,
    get_dataset_row_count,
    list_sqlite_tables,
    read_dataset,
    read_sqlite_query,
    read_tabular,
)
from workbench.data.sampling import (
    MAX_ANALYSIS_ROWS,
    MAX_VISUALIZATION_ROWS,
    sample_for_analysis,
    sample_for_visualization,
)

__all__ = [
    "COMPARE_MAX_ANALYSIS_ROWS",
    "MAX_ANALYSIS_ROWS",
    "MAX_PDF_EXTRACT_CHARS",
    "MAX_PDF_PAGES",
    "MAX_TEXT_EXTRACT_CHARS",
    "MAX_VISUALIZATION_ROWS",
    "MAX_XML_DEPTH",
    "MEAN_DRIFT_PCT",
    "MISSINGNESS_DRIFT_PCT",
    "_DTD_BYTE_PATTERNS",
    "_HTMLTableParser",
    "_ROW_COUNT_CACHE",
    "_TranscodingStream",
    "_detect_xml_encoding",
    "_flatten_xml_element",
    "_is_numeric_series",
    "_numeric_mean",
    "_numeric_std",
    "_read_html_from_buffer",
    "_read_pdf_from_buffer",
    "_read_xml_from_buffer",
    "_reject_dtd",
    "benjamini_hochberg_correction",
    "calculate_anova",
    "calculate_vif",
    "column_drift_rows",
    "compute_mutual_information",
    "compute_outlier_summary",
    "create_interaction_feature",
    "detect_tukey_outliers",
    "drop_missing_values",
    "encode_features",
    "fill_missing_values",
    "get_dataset_row_count",
    "hygiene_index",
    "hygiene_metrics",
    "list_sqlite_tables",
    "merge_frames",
    "quality_index",
    "quality_metrics",
    "read_dataset",
    "read_sqlite_query",
    "read_tabular",
    "remove_duplicates",
    "sample_for_analysis",
    "sample_for_visualization",
    "scale_features",
    "schema_diff",
    "transform_power",
]
