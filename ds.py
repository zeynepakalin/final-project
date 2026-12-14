"""Reproducible machine learning pipeline for TidyTuesday urban health metrics.

The functions in this module are pure, deterministic, and contain no plotting
or print statements. Modeling helpers return metrics and arrays that notebooks
can visualize.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "health.csv"

INCOME_ORDER = {
    "Low income": 1,
    "Lower Middle": 2,
    "Upper Middle": 3,
    "High income": 4,
}

REGRESSION_TARGET = "HL_SHP_HOS_2025"
CLASS_LABEL = "hospital_access_class"

NUMERIC_MODEL_FEATURES = [
    "log_population",
    "log_area_km2",
    "population_density",
    "hospitals_per_100k",
    "pharmacies_per_100k",
    "hospital_density_km2",
    "pharmacy_density_km2",
    "pharmacy_access_share",
    "hospital_data_missing",
    "pharmacy_data_missing",
    "hospital_access_missing",
    "pharmacy_access_missing",
    "income_missing",
    "income_ordinal",
]

CATEGORICAL_MODEL_FEATURES = ["GC_DEV_USR_2025"]

CLUSTER_FEATURES = [
    "log_population",
    "log_area_km2",
    "log_hospitals_per_100k",
    "log_pharmacies_per_100k",
    "hospital_access_share",
    "pharmacy_access_share",
    "hospital_metrics_missing",
    "pharmacy_metrics_missing",
]


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the TidyTuesday health CSV into a DataFrame.

    Args:
        path: Optional path to a CSV file. Defaults to ``data/health.csv``.

    Returns:
        Raw data with one row per urban centre.
    """
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    return pd.read_csv(csv_path)


def initial_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Return a compact, testable summary of a raw or cleaned table.

    Args:
        data: Input table.

    Returns:
        Dictionary with shape, missingness, and column-type information.
    """
    missing = data.isna().sum()
    return {
        "n_rows": int(data.shape[0]),
        "n_cols": int(data.shape[1]),
        "n_duplicates": int(data.duplicated().sum()),
        "missing_total": int(missing.sum()),
        "missing_by_column": missing.astype(int).to_dict(),
        "numeric_columns": data.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": data.select_dtypes(exclude=[np.number]).columns.tolist(),
    }


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Standardize identifiers, drop invalid rows, and clip access shares.

    Missing facility counts are retained. Feature engineering adds explicit
    missingness flags; model pipelines impute numeric values using training
    data rather than silently treating missingness as zero facilities.

    Args:
        data: Raw urban-centre table.

    Returns:
        Cleaned copy of ``data``.
    """
    cleaned = data.copy()
    cleaned = cleaned.drop_duplicates(subset=["ID_UC_G0"], keep="first")

    name_col = "GC_UCN_MAI_2025"
    if name_col in cleaned.columns:
        cleaned[name_col] = cleaned[name_col].fillna("Unknown").astype(str).str.strip()

    for col in ["GC_CNT_GAD_2025", "GC_DEV_WIG_2025", "GC_DEV_USR_2025"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    cleaned = cleaned.loc[cleaned["GC_POP_TOT_2025"] > 0]
    cleaned = cleaned.loc[cleaned["GC_UCA_KM2_2025"] > 0]

    for share_col in ["HL_SHP_HOS_2025", "HL_SHP_PHA_2025"]:
        if share_col in cleaned.columns:
            cleaned[share_col] = cleaned[share_col].clip(lower=0, upper=100)

    return cleaned.reset_index(drop=True)


def feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Create modeling features, missingness flags, and access classes.

    Args:
        data: Cleaned urban-centre table.

    Returns:
        Copy of ``data`` with engineered columns.
    """
    featured = data.copy()
    population = featured["GC_POP_TOT_2025"].astype(float)
    area = featured["GC_UCA_KM2_2025"].astype(float)

    featured["log_population"] = np.log1p(population)
    featured["log_area_km2"] = np.log1p(area)
    featured["population_density"] = population / area

    featured["hospital_data_missing"] = featured["HL_FCL_HOS_2024"].isna().astype(int)
    featured["pharmacy_data_missing"] = featured["HL_FCL_PHA_2024"].isna().astype(int)
    featured["hospital_access_missing"] = featured["HL_SHP_HOS_2025"].isna().astype(int)
    featured["pharmacy_access_missing"] = featured["HL_SHP_PHA_2025"].isna().astype(int)
    featured["income_missing"] = featured["GC_DEV_WIG_2025"].isna().astype(int)

    featured["hospitals_per_100k"] = featured["HL_FCL_HOS_2024"] / population * 100_000
    featured["pharmacies_per_100k"] = featured["HL_FCL_PHA_2024"] / population * 100_000
    featured["hospital_density_km2"] = featured["HL_FDE_HOS_2024"]
    featured["pharmacy_density_km2"] = featured["HL_FDE_PHA_2024"]

    featured["hospital_access_share"] = featured["HL_SHP_HOS_2025"]
    featured["pharmacy_access_share"] = featured["HL_SHP_PHA_2025"]
    featured["log_hospitals_per_100k"] = np.log1p(featured["hospitals_per_100k"])
    featured["log_pharmacies_per_100k"] = np.log1p(featured["pharmacies_per_100k"])
    featured["hospital_metrics_missing"] = (
        featured["hospital_data_missing"] | featured["hospital_access_missing"]
    )
    featured["pharmacy_metrics_missing"] = (
        featured["pharmacy_data_missing"] | featured["pharmacy_access_missing"]
    )

    featured["income_ordinal"] = (
        featured["GC_DEV_WIG_2025"].map(INCOME_ORDER).fillna(0).astype(int)
    )
    featured[CLASS_LABEL] = _access_class(featured["HL_SHP_HOS_2025"])
    return featured


def _access_class(hospital_share: pd.Series) -> pd.Series:
    """Map hospital-access percentages into low, medium, and high classes."""
    labels = np.select(
        [hospital_share < 20, hospital_share <= 50],
        ["low", "medium"],
        default="high",
    )
    return pd.Series(labels, index=hospital_share.index, dtype="object").where(
        hospital_share.notna()
    )


def _supervised_frame(data: pd.DataFrame, target: str) -> pd.DataFrame:
    """Return rows that have a finite target and complete model features."""
    required = NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES + [target]
    frame = data.dropna(subset=[target]).copy()
    return frame.loc[:, required]


def _preprocessor() -> ColumnTransformer:
    """Build a preprocessing transformer for numeric and categorical features."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_MODEL_FEATURES),
            ("categorical", categorical, CATEGORICAL_MODEL_FEATURES),
        ]
    )


def split_supervised(
    data: pd.DataFrame,
    target: str,
    *,
    stratify: pd.Series | None = None,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a deterministic train/test split.

    Args:
        data: Feature table that includes ``target``.
        target: Outcome column name.
        stratify: Optional stratification labels.
        test_size: Fraction of rows held out for testing.

    Returns:
        Training features, test features, training target, test target.
    """
    features = data.drop(columns=[target])
    labels = data[target]
    return train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )


def run_regression(data: pd.DataFrame) -> dict[str, Any]:
    """Predict the share of people living within 1 km of a hospital.

    Args:
        data: Feature-engineered urban-centre table.

    Returns:
        Metrics plus test-set predictions for visualization.
    """
    frame = _supervised_frame(data, REGRESSION_TARGET)
    x_train, x_test, y_train, y_test = split_supervised(frame, REGRESSION_TARGET)
    model = Pipeline(
        steps=[
            ("preprocess", _preprocessor()),
            ("model", LinearRegression()),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return {
        "task": "regression",
        "target": REGRESSION_TARGET,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "y_true": np.asarray(y_test, dtype=float),
        "y_pred": np.asarray(predictions, dtype=float),
        "model": model,
    }


def run_classification(data: pd.DataFrame) -> dict[str, Any]:
    """Classify urban centres as low, medium, or high hospital access.

    Args:
        data: Feature-engineered urban-centre table.

    Returns:
        Accuracy, macro F1, one-vs-rest ROC-AUC, and test predictions.
    """
    frame = _supervised_frame(data, CLASS_LABEL)
    frame = frame.dropna(subset=[CLASS_LABEL])
    stratify = frame[CLASS_LABEL]
    x_train, x_test, y_train, y_test = split_supervised(
        frame,
        CLASS_LABEL,
        stratify=stratify,
    )
    model = Pipeline(
        steps=[
            ("preprocess", _preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    classes = model.named_steps["model"].classes_
    return {
        "task": "classification",
        "target": CLASS_LABEL,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "classes": classes.tolist(),
        "class_counts": y_train.value_counts().to_dict(),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions, average="macro")),
        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=classes,
            )
        ),
        "y_true": np.asarray(y_test),
        "y_pred": np.asarray(predictions),
        "model": model,
    }


def run_clustering(
    data: pd.DataFrame,
    k_candidates: tuple[int, ...] = tuple(range(2, 11)),
    covariance_type: str = "tied",
) -> dict[str, Any]:
    """Cluster urban centres by size, infrastructure, and access features.

    Gaussian mixture models are fit for each candidate ``k`` using shared
    (tied) covariance by default to avoid fitting a separate full covariance
    matrix for every component. The selected model has the lowest BIC.
    Missing values are median-imputed while coverage flags remain features.
    Calinski-Harabasz is computed from a KMeans partition with the same ``k``.

    Args:
        data: Feature-engineered urban-centre table.
        k_candidates: Cluster counts to compare by BIC.
        covariance_type: Covariance structure passed to ``GaussianMixture``.

    Returns:
        Selected ``k``, BIC, Calinski-Harabasz score, labels, and scaled
        features for visualization.
    """
    frame = data[CLUSTER_FEATURES].copy()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    # Preserve missingness as an explicit signal; median imputation is only
    # for model compatibility and is never interpreted as observed zero.
    frame = frame.fillna(frame.median())
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame)

    bic_by_k: dict[int, float] = {}
    models: dict[int, GaussianMixture] = {}
    for n_clusters in k_candidates:
        mixture = GaussianMixture(
            n_components=n_clusters,
            covariance_type=covariance_type,
            random_state=RANDOM_STATE,
        )
        mixture.fit(scaled)
        bic_by_k[n_clusters] = float(mixture.bic(scaled))
        models[n_clusters] = mixture

    best_k = min(bic_by_k, key=bic_by_k.get)
    labels = models[best_k].predict(scaled)
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    hard_labels = kmeans.fit_predict(scaled)
    return {
        "task": "clustering",
        "covariance_type": covariance_type,
        "n_rows": int(frame.shape[0]),
        "k": int(best_k),
        "bic": bic_by_k[best_k],
        "bic_by_k": bic_by_k,
        "calinski_harabasz": float(calinski_harabasz_score(scaled, hard_labels)),
        "labels": labels,
        "hard_labels": hard_labels,
        "features": frame.reset_index(drop=True),
        "scaled_features": scaled,
    }
