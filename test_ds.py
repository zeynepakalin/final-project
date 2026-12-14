"""Unit tests for the urban health metrics pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ds import (
    CLASS_LABEL,
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    REGRESSION_TARGET,
    clean_data,
    feature_engineering,
    initial_summary,
    load_data,
    run_classification,
    run_clustering,
    run_regression,
    split_supervised,
)


def _tiny_raw_frame() -> pd.DataFrame:
    """Build a small but realistic table for isolated tests."""
    return pd.DataFrame(
        {
            "ID_UC_G0": [1, 2, 3, 4, 5, 6],
            "GC_UCN_MAI_2025": ["A", None, "C", "D", "E", "F"],
            "GC_CNT_GAD_2025": ["X"] * 6,
            "GC_UCA_KM2_2025": [10, 20, 30, 40, 50, 0],
            "GC_POP_TOT_2025": [100_000, 200_000, 80_000, 150_000, 90_000, 70_000],
            "GC_DEV_WIG_2025": [
                "Low income",
                "Lower Middle",
                "Upper Middle",
                "High income",
                "Low income",
                "High income",
            ],
            "GC_DEV_USR_2025": ["Europe"] * 6,
            "HL_FCL_HOS_2024": [2.0, np.nan, 8.0, 4.0, 1.0, 3.0],
            "HL_FCL_PHA_2024": [np.nan, 5.0, 6.0, 2.0, np.nan, 1.0],
            "HL_FDE_HOS_2024": [0.2, np.nan, 0.3, 0.1, 0.05, 0.2],
            "HL_FDE_PHA_2024": [np.nan, 0.2, 0.2, 0.05, np.nan, 0.1],
            "HL_FPC_HOS_2025": [0.00002, np.nan, 0.0001, 0.00003, 0.00001, 0.00004],
            "HL_FPC_PHA_2025": [np.nan, 0.00002, 0.00007, 0.00001, np.nan, 0.00001],
            "HL_POP_HOS_2025": [10_000, 20_000, 40_000, 30_000, 5_000, 8_000],
            "HL_POP_PHA_2025": [np.nan, 15_000, 20_000, 10_000, np.nan, 4_000],
            "HL_SHP_HOS_2025": [10.0, 25.0, 80.0, 55.0, 5.0, 12.0],
            "HL_SHP_PHA_2025": [np.nan, 18.0, 40.0, 22.0, np.nan, 8.0],
        }
    )


def _balanced_model_frame(n_per_class: int = 24) -> pd.DataFrame:
    """Create a larger synthetic table so models can be trained in tests."""
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    classes = [
        ("Low income", "Sub-Saharan Africa", 8.0, 2.0),
        ("Upper Middle", "Europe", 35.0, 6.0),
        ("High income", "Northern America", 70.0, 12.0),
    ]
    urban_id = 1
    for income, region, share, hospitals in classes:
        for _ in range(n_per_class):
            population = float(rng.integers(60_000, 400_000))
            area = float(rng.integers(10, 80))
            rows.append(
                {
                    "ID_UC_G0": urban_id,
                    "GC_UCN_MAI_2025": f"City {urban_id}",
                    "GC_CNT_GAD_2025": "Testland",
                    "GC_UCA_KM2_2025": area,
                    "GC_POP_TOT_2025": population,
                    "GC_DEV_WIG_2025": income,
                    "GC_DEV_USR_2025": region,
                    "HL_FCL_HOS_2024": hospitals + rng.normal(0, 0.4),
                    "HL_FCL_PHA_2024": hospitals + rng.normal(0, 1.0),
                    "HL_FDE_HOS_2024": max(hospitals / area, 0.001),
                    "HL_FDE_PHA_2024": max((hospitals + 1) / area, 0.001),
                    "HL_FPC_HOS_2025": hospitals / population,
                    "HL_FPC_PHA_2025": (hospitals + 1) / population,
                    "HL_POP_HOS_2025": population * share / 100,
                    "HL_POP_PHA_2025": population * (share * 0.6) / 100,
                    "HL_SHP_HOS_2025": share + float(rng.normal(0, 3)),
                    "HL_SHP_PHA_2025": max(share * 0.5 + float(rng.normal(0, 4)), 0),
                }
            )
            urban_id += 1
    return pd.DataFrame(rows)


def test_load_data_reads_tidytuesday_csv():
    data = load_data(DEFAULT_DATA_PATH)
    assert data.shape[0] > 1000
    assert "HL_SHP_HOS_2025" in data.columns


def test_load_data_from_custom_path(tmp_path: Path):
    source = _tiny_raw_frame()
    csv_path = tmp_path / "sample.csv"
    source.to_csv(csv_path, index=False)
    loaded = load_data(csv_path)
    assert loaded.shape == source.shape
    assert list(loaded.columns) == list(source.columns)


def test_initial_summary_counts_missing_values():
    summary = initial_summary(_tiny_raw_frame())
    assert summary["n_rows"] == 6
    assert summary["n_cols"] == 17
    assert summary["missing_by_column"]["GC_UCN_MAI_2025"] == 1
    assert summary["missing_total"] > 0


def test_clean_data_drops_nonpositive_area_and_fills_names():
    cleaned = clean_data(_tiny_raw_frame())
    assert (cleaned["GC_UCA_KM2_2025"] > 0).all()
    assert cleaned.shape[0] == 5
    assert "Unknown" in set(cleaned["GC_UCN_MAI_2025"])


def test_clean_data_clips_out_of_range_shares():
    messy = _tiny_raw_frame()
    messy.loc[0, "HL_SHP_HOS_2025"] = 140
    messy.loc[1, "HL_SHP_HOS_2025"] = -5
    cleaned = clean_data(messy)
    assert cleaned["HL_SHP_HOS_2025"].between(0, 100).all()


def test_feature_engineering_creates_flags_and_classes():
    featured = feature_engineering(clean_data(_tiny_raw_frame()))
    assert featured["hospital_data_missing"].isin([0, 1]).all()
    assert featured["log_population"].notna().all()
    assert set(featured[CLASS_LABEL].dropna().unique()).issubset(
        {"low", "medium", "high"}
    )


def test_feature_engineering_preserves_missing_counts_and_adds_flags():
    featured = feature_engineering(clean_data(_tiny_raw_frame()))
    missing_hospitals = featured["hospital_data_missing"] == 1
    assert missing_hospitals.any()
    assert featured.loc[missing_hospitals, "hospitals_per_100k"].isna().all()
    assert featured.loc[missing_hospitals, "hospital_access_missing"].isin([0, 1]).all()
    assert featured.loc[featured["HL_SHP_PHA_2025"].isna(), "pharmacy_access_share"].isna().all()


def test_train_test_split_is_deterministic():
    featured = feature_engineering(clean_data(_balanced_model_frame()))
    frame = featured.dropna(subset=[REGRESSION_TARGET]).copy()
    first = split_supervised(frame[["log_population", REGRESSION_TARGET]], REGRESSION_TARGET)
    second = split_supervised(
        frame[["log_population", REGRESSION_TARGET]], REGRESSION_TARGET
    )
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_series_equal(first[2], second[2])


def test_run_regression_returns_r2_and_rmse():
    featured = feature_engineering(clean_data(_balanced_model_frame()))
    result = run_regression(featured)
    assert set(result) >= {"r2", "rmse", "y_true", "y_pred"}
    assert np.isfinite(result["r2"])
    assert result["rmse"] >= 0
    assert result["n_test"] == len(result["y_true"]) == len(result["y_pred"])


def test_run_classification_reports_imbalance_aware_metrics():
    featured = feature_engineering(clean_data(_balanced_model_frame()))
    result = run_classification(featured)
    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["f1"] <= 1
    assert 0 <= result["roc_auc"] <= 1
    assert {"low", "medium", "high"}.issuperset(set(result["classes"]))


def test_run_clustering_selects_k_and_returns_scores():
    featured = feature_engineering(clean_data(_balanced_model_frame()))
    result = run_clustering(featured, k_candidates=(2, 3))
    assert result["k"] in {2, 3}
    assert np.isfinite(result["bic"])
    assert result["calinski_harabasz"] > 0
    assert len(result["labels"]) == result["n_rows"]


def test_pipeline_handles_nan_facility_counts_without_failing():
    data = _balanced_model_frame()
    data.loc[data.sample(12, random_state=RANDOM_STATE).index, "HL_FCL_PHA_2024"] = np.nan
    featured = feature_engineering(clean_data(data))
    regression = run_regression(featured)
    classification = run_classification(featured)
    assert np.isfinite(regression["rmse"])
    assert np.isfinite(classification["f1"])


def test_small_but_valid_data_still_trains():
    data = _balanced_model_frame(n_per_class=8)
    featured = feature_engineering(clean_data(data))
    result = run_regression(featured)
    assert result["n_train"] + result["n_test"] == featured.shape[0]
    assert result["n_train"] > result["n_test"]
