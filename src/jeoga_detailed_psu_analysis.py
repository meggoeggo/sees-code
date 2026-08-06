from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CLASS_ORDER = [
    "forest",
    "shrub",
    "grass",
    "crop",
    "water",
    "wetland",
    "built",
    "bare",
    "snow",
    "other",
]

CORRELATION_METRICS = [
    "class_richness",
    "shannon_diversity",
    "simpson_diversity",
    "shannon_evenness",
    "dominant_class_share",
    "edge_density",
    "same_class_adjacency",
    "patch_count",
    "mean_patch_size",
    "largest_patch_share",
    "spatial_clustering_z",
    "forest_share",
    "built_share",
    "grass_share",
    "shrub_share",
]

THEMATIC_SCHEMES: dict[str, Callable[[str], str]] = {
    "Exact 10-class": lambda value: value,
    "Sparse classes combined": lambda value: (
        "other/sparse"
        if value in {"crop", "wetland", "bare", "snow", "other"}
        else value
    ),
    "Broad 5-class": lambda value: (
        "woody vegetation"
        if value in {"forest", "shrub"}
        else "herbaceous/agriculture"
        if value in {"grass", "crop"}
        else "water/wetland"
        if value in {"water", "wetland"}
        else "built"
        if value == "built"
        else "sparse/other"
    ),
    "Vegetation vs. non-vegetation": lambda value: (
        "vegetation"
        if value in {"forest", "shrub", "grass", "crop", "wetland"}
        else "non-vegetation"
    ),
    "Built vs. non-built": lambda value: (
        "built" if value == "built" else "non-built"
    ),
}


@dataclass(frozen=True)
class MonteCarloConfig:
    bootstrap_iterations: int = 5000
    permutation_iterations: int = 10000
    spatial_permutations: int = 2000
    random_seed: int = 20260801


def validate_input_columns(data: pd.DataFrame) -> None:
    required = {"psu", "ssu", "reference_class", "worldcover_class"}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            "The paired-classification CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )


def load_analysis_data(
    paired_csv: Path,
    session_json: Path | None,
) -> pd.DataFrame:
    data = pd.read_csv(paired_csv)
    validate_input_columns(data)

    data["reference_class"] = (
        data["reference_class"].astype(str).str.strip().str.lower()
    )
    data["worldcover_class"] = (
        data["worldcover_class"].astype(str).str.strip().str.lower()
    )

    invalid_reference = sorted(
        set(data["reference_class"]) - set(CLASS_ORDER)
    )
    invalid_worldcover = sorted(
        set(data["worldcover_class"]) - set(CLASS_ORDER)
    )

    if invalid_reference:
        raise ValueError(
            f"Unexpected reference classes: {invalid_reference}"
        )

    if invalid_worldcover:
        raise ValueError(
            f"Unexpected WorldCover classes: {invalid_worldcover}"
        )

    coordinate_columns_exist = {"lat", "lon"}.issubset(data.columns)
    coordinates_are_complete = (
        coordinate_columns_exist
        and data["lat"].notna().all()
        and data["lon"].notna().all()
    )

    if not coordinates_are_complete:
        if session_json is None:
            raise ValueError(
                "The CSV does not contain complete coordinates. "
                "Provide the AaP3Km session JSON with --session-json."
            )

        with session_json.open(encoding="utf-8") as file:
            session = json.load(file)

        session_samples = pd.DataFrame(session["samples"])
        needed = [
            "ssu",
            "lat",
            "lon",
            "psu_center_lat",
            "psu_center_lon",
        ]

        missing_session_columns = set(needed) - set(session_samples.columns)

        if missing_session_columns:
            raise ValueError(
                "Session JSON is missing required fields: "
                + ", ".join(sorted(missing_session_columns))
            )

        data = data.drop(
            columns=[
                column
                for column in [
                    "lat",
                    "lon",
                    "psu_center_lat",
                    "psu_center_lon",
                ]
                if column in data.columns
            ]
        )

        data = data.merge(
            session_samples[needed],
            on="ssu",
            how="left",
            validate="one_to_one",
        )

    if data[["lat", "lon"]].isna().any().any():
        raise ValueError(
            "Coordinates remain missing after merging the session JSON."
        )

    data["correct"] = (
        data["reference_class"] == data["worldcover_class"]
    ).astype(int)

    psu_sizes = data.groupby("psu").size()

    if len(psu_sizes) != 36:
        raise ValueError(
            f"Expected 36 PSUs, found {len(psu_sizes)}."
        )

    unexpected_sizes = psu_sizes[psu_sizes != 100]

    if not unexpected_sizes.empty:
        raise ValueError(
            "Every PSU should contain 100 SSUs. Unexpected sizes:\n"
            + unexpected_sizes.to_string()
        )

    return data


def construct_grid(group: pd.DataFrame, column: str) -> np.ndarray:
    latitude_values = sorted(group["lat"].unique(), reverse=True)
    longitude_values = sorted(group["lon"].unique())

    if len(latitude_values) != 10 or len(longitude_values) != 10:
        raise ValueError(
            f"{group['psu'].iloc[0]} does not form a 10 × 10 grid."
        )

    latitude_index = {
        value: index for index, value in enumerate(latitude_values)
    }
    longitude_index = {
        value: index for index, value in enumerate(longitude_values)
    }

    grid = np.empty((10, 10), dtype=object)

    for row in group.itertuples(index=False):
        grid[
            latitude_index[row.lat],
            longitude_index[row.lon],
        ] = getattr(row, column)

    return grid


def calculate_adjacency_metrics(
    grid: np.ndarray,
) -> tuple[float, float, int]:
    unlike_pairs = 0
    like_pairs = 0
    total_pairs = 0

    rows, columns = grid.shape

    for row in range(rows):
        for column in range(columns):
            if row + 1 < rows:
                total_pairs += 1

                if grid[row, column] == grid[row + 1, column]:
                    like_pairs += 1
                else:
                    unlike_pairs += 1

            if column + 1 < columns:
                total_pairs += 1

                if grid[row, column] == grid[row, column + 1]:
                    like_pairs += 1
                else:
                    unlike_pairs += 1

    edge_density = unlike_pairs / total_pairs
    same_class_adjacency = like_pairs / total_pairs

    return edge_density, same_class_adjacency, total_pairs


def calculate_patch_metrics(
    grid: np.ndarray,
) -> tuple[int, float, float]:
    visited = np.zeros(grid.shape, dtype=bool)
    patch_sizes: list[int] = []

    rows, columns = grid.shape

    for starting_row in range(rows):
        for starting_column in range(columns):
            if visited[starting_row, starting_column]:
                continue

            target_class = grid[starting_row, starting_column]
            queue = deque([(starting_row, starting_column)])
            visited[starting_row, starting_column] = True
            patch_size = 0

            while queue:
                row, column = queue.popleft()
                patch_size += 1

                for row_offset, column_offset in [
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                ]:
                    next_row = row + row_offset
                    next_column = column + column_offset

                    if not (
                        0 <= next_row < rows
                        and 0 <= next_column < columns
                    ):
                        continue

                    if visited[next_row, next_column]:
                        continue

                    if grid[next_row, next_column] != target_class:
                        continue

                    visited[next_row, next_column] = True
                    queue.append((next_row, next_column))

            patch_sizes.append(patch_size)

    patch_count = len(patch_sizes)
    mean_patch_size = float(np.mean(patch_sizes))
    largest_patch_share = max(patch_sizes) / grid.size

    return patch_count, mean_patch_size, largest_patch_share


def calculate_spatial_randomization(
    grid: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    observed_edge_density, _, _ = calculate_adjacency_metrics(grid)
    flattened = grid.ravel().copy()

    # Generate independent random permutations in one batch. Each
    # row preserves the observed class totals within the PSU.
    permutation_indices = np.argsort(
        rng.random((permutations, flattened.size)),
        axis=1,
    )
    randomized = flattened[permutation_indices].reshape(
        permutations, *grid.shape
    )

    vertical_unlike = np.sum(
        randomized[:, :-1, :] != randomized[:, 1:, :],
        axis=(1, 2),
    )
    horizontal_unlike = np.sum(
        randomized[:, :, :-1] != randomized[:, :, 1:],
        axis=(1, 2),
    )
    total_pairs = (grid.shape[0] - 1) * grid.shape[1] + (
        grid.shape[1] - 1
    ) * grid.shape[0]
    randomized_edge_densities = (
        vertical_unlike + horizontal_unlike
    ) / total_pairs

    random_mean = float(randomized_edge_densities.mean())
    random_standard_deviation = float(
        randomized_edge_densities.std(ddof=1)
    )

    if random_standard_deviation == 0:
        z_score = np.nan
    else:
        z_score = (
            observed_edge_density - random_mean
        ) / random_standard_deviation

    # Lower edge density than randomized layouts indicates stronger
    # same-class spatial clustering.
    lower_tail_p = (
        1
        + np.sum(
            randomized_edge_densities <= observed_edge_density
        )
    ) / (permutations + 1)

    return z_score, lower_tail_p, random_mean


def calculate_psu_metrics(
    data: pd.DataFrame,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    records: list[dict[str, float | int | str]] = []

    for psu, group in data.groupby("psu", sort=True):
        class_counts = group["reference_class"].value_counts()
        class_proportions = class_counts / len(group)

        class_richness = int((class_counts > 0).sum())
        shannon_diversity = float(
            -sum(
                proportion * math.log(proportion)
                for proportion in class_proportions
                if proportion > 0
            )
        )
        simpson_diversity = float(
            1 - sum(
                proportion ** 2
                for proportion in class_proportions
            )
        )

        if class_richness > 1:
            shannon_evenness = (
                shannon_diversity / math.log(class_richness)
            )
        else:
            shannon_evenness = 0.0

        dominant_class = class_counts.idxmax()
        dominant_class_share = float(class_proportions.max())

        reference_grid = construct_grid(group, "reference_class")
        edge_density, same_class_adjacency, adjacency_pairs = (
            calculate_adjacency_metrics(reference_grid)
        )
        patch_count, mean_patch_size, largest_patch_share = (
            calculate_patch_metrics(reference_grid)
        )
        (
            spatial_clustering_z,
            spatial_clustering_p,
            randomized_edge_mean,
        ) = calculate_spatial_randomization(
            reference_grid,
            permutations=config.spatial_permutations,
            rng=rng,
        )

        mismatches = (
            group.loc[group["correct"] == 0]
            .groupby(["reference_class", "worldcover_class"])
            .size()
            .sort_values(ascending=False)
        )

        if mismatches.empty:
            largest_mismatch = ""
            largest_mismatch_count = 0
        else:
            reference_class, mapped_class = mismatches.index[0]
            largest_mismatch = (
                f"{reference_class} → {mapped_class}"
            )
            largest_mismatch_count = int(mismatches.iloc[0])

        record: dict[str, float | int | str] = {
            "psu": psu,
            "total_ssus": int(len(group)),
            "correct_ssus": int(group["correct"].sum()),
            "incorrect_ssus": int((1 - group["correct"]).sum()),
            "accuracy": float(group["correct"].mean()),
            "class_richness": class_richness,
            "shannon_diversity": shannon_diversity,
            "simpson_diversity": simpson_diversity,
            "shannon_evenness": shannon_evenness,
            "dominant_class": dominant_class,
            "dominant_class_share": dominant_class_share,
            "edge_density": edge_density,
            "same_class_adjacency": same_class_adjacency,
            "adjacency_pairs": adjacency_pairs,
            "patch_count": patch_count,
            "mean_patch_size": mean_patch_size,
            "largest_patch_share": largest_patch_share,
            "spatial_clustering_z": spatial_clustering_z,
            "spatial_clustering_p": spatial_clustering_p,
            "randomized_edge_mean": randomized_edge_mean,
            "largest_mismatch": largest_mismatch,
            "largest_mismatch_count": largest_mismatch_count,
            "center_lat": float(group["psu_center_lat"].iloc[0]),
            "center_lon": float(group["psu_center_lon"].iloc[0]),
        }

        for class_name in CLASS_ORDER:
            count = int(class_counts.get(class_name, 0))
            record[f"{class_name}_count"] = count
            record[f"{class_name}_share"] = count / len(group)

        records.append(record)

    return pd.DataFrame(records).sort_values("psu").reset_index(
        drop=True
    )


def vectorized_permutation_p_value(
    x: np.ndarray,
    y: np.ndarray,
    observed_rho: float,
    iterations: int,
    rng: np.random.Generator,
) -> float:
    x_rank = rankdata(x)
    y_rank = rankdata(y)

    x_centered = x_rank - x_rank.mean()
    x_norm = np.sqrt(np.sum(x_centered ** 2))

    # Sorting independent random scores yields a uniform random
    # permutation for each row and allows all correlations to be
    # calculated as one vectorized operation.
    permutation_indices = np.argsort(
        rng.random((iterations, len(y_rank))),
        axis=1,
    )
    permuted_y = y_rank[permutation_indices]
    y_centered = permuted_y - permuted_y.mean(axis=1, keepdims=True)
    denominators = x_norm * np.sqrt(
        np.sum(y_centered ** 2, axis=1)
    )
    numerators = y_centered @ x_centered
    valid = denominators > 0
    permuted_rho = numerators[valid] / denominators[valid]

    exceedances = np.sum(
        np.abs(permuted_rho) >= abs(observed_rho)
    )
    return (exceedances + 1) / (len(permuted_rho) + 1)


def bootstrap_spearman_interval(
    x: np.ndarray,
    y: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    sample_size = len(x)
    bootstrap_values: list[np.ndarray] = []
    collected = 0

    while collected < iterations:
        batch_size = max(iterations - collected, 500)
        indices = rng.integers(
            0,
            sample_size,
            size=(batch_size, sample_size),
        )
        sampled_x = x[indices]
        sampled_y = y[indices]

        x_rank = rankdata(sampled_x, axis=1)
        y_rank = rankdata(sampled_y, axis=1)
        x_centered = x_rank - x_rank.mean(axis=1, keepdims=True)
        y_centered = y_rank - y_rank.mean(axis=1, keepdims=True)
        denominators = np.sqrt(
            np.sum(x_centered ** 2, axis=1)
            * np.sum(y_centered ** 2, axis=1)
        )
        valid = denominators > 0
        values = (
            np.sum(x_centered * y_centered, axis=1)[valid]
            / denominators[valid]
        )
        bootstrap_values.append(values)
        collected += len(values)

    combined = np.concatenate(bootstrap_values)[:iterations]
    lower, upper = np.quantile(combined, [0.025, 0.975])
    return float(lower), float(upper)


def calculate_correlation_table(
    psu_metrics: pd.DataFrame,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 1)
    accuracy = psu_metrics["accuracy"].to_numpy()
    records: list[dict[str, float | str]] = []

    for metric in CORRELATION_METRICS:
        values = psu_metrics[metric].to_numpy()
        result = spearmanr(values, accuracy)
        rho = float(result.statistic)
        asymptotic_p = float(result.pvalue)

        bootstrap_lower, bootstrap_upper = (
            bootstrap_spearman_interval(
                values,
                accuracy,
                iterations=config.bootstrap_iterations,
                rng=rng,
            )
        )

        permutation_p = vectorized_permutation_p_value(
            values,
            accuracy,
            observed_rho=rho,
            iterations=config.permutation_iterations,
            rng=rng,
        )

        records.append({
            "metric": metric,
            "spearman_rho": rho,
            "asymptotic_p_value": asymptotic_p,
            "permutation_p_value": permutation_p,
            "bootstrap_ci_lower": bootstrap_lower,
            "bootstrap_ci_upper": bootstrap_upper,
            "psu_count": len(psu_metrics),
        })

    return (
        pd.DataFrame(records)
        .sort_values("permutation_p_value")
        .reset_index(drop=True)
    )


def cluster_bootstrap_overall_accuracy(
    psu_metrics: pd.DataFrame,
    config: MonteCarloConfig,
) -> dict[str, float]:
    rng = np.random.default_rng(config.random_seed + 2)
    values = psu_metrics["accuracy"].to_numpy()
    psu_count = len(values)

    bootstrap_means = np.empty(config.bootstrap_iterations)

    for index in range(config.bootstrap_iterations):
        bootstrap_means[index] = rng.choice(
            values,
            size=psu_count,
            replace=True,
        ).mean()

    lower, upper = np.quantile(
        bootstrap_means,
        [0.025, 0.975],
    )

    return {
        "overall_accuracy": float(values.mean()),
        "cluster_bootstrap_ci_lower": float(lower),
        "cluster_bootstrap_ci_upper": float(upper),
        "psu_accuracy_standard_deviation": float(
            values.std(ddof=1)
        ),
    }


def calculate_kappa_summary(data: pd.DataFrame) -> dict[str, float]:
    observed_agreement = float(data["correct"].mean())
    reference_proportions = data["reference_class"].value_counts(
        normalize=True
    )
    mapped_proportions = data["worldcover_class"].value_counts(
        normalize=True
    )
    expected_agreement = float(
        sum(
            reference_proportions.get(class_name, 0.0)
            * mapped_proportions.get(class_name, 0.0)
            for class_name in CLASS_ORDER
        )
    )

    if expected_agreement == 1:
        kappa = np.nan
    else:
        kappa = (
            observed_agreement - expected_agreement
        ) / (1 - expected_agreement)

    return {
        "observed_agreement": observed_agreement,
        "expected_chance_agreement": expected_agreement,
        "cohens_kappa": float(kappa),
    }


def calculate_class_accuracy(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    confusion = pd.crosstab(
        data["reference_class"],
        data["worldcover_class"],
    ).reindex(
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
        fill_value=0,
    )

    rows = []

    for class_name in CLASS_ORDER:
        correct = int(confusion.loc[class_name, class_name])
        reference_total = int(confusion.loc[class_name].sum())
        mapped_total = int(confusion[class_name].sum())

        producer_accuracy = (
            correct / reference_total
            if reference_total > 0
            else np.nan
        )
        user_accuracy = (
            correct / mapped_total
            if mapped_total > 0
            else np.nan
        )

        rows.append({
            "class": class_name,
            "reference_total": reference_total,
            "mapped_total": mapped_total,
            "correct": correct,
            "producer_accuracy": producer_accuracy,
            "omission_error": (
                1 - producer_accuracy
                if np.isfinite(producer_accuracy)
                else np.nan
            ),
            "user_accuracy": user_accuracy,
            "commission_error": (
                1 - user_accuracy
                if np.isfinite(user_accuracy)
                else np.nan
            ),
        })

    return confusion, pd.DataFrame(rows)


def calculate_thematic_sensitivity(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_records = []
    psu_records = []

    for scheme_name, mapper in THEMATIC_SCHEMES.items():
        reference = data["reference_class"].map(mapper)
        mapped = data["worldcover_class"].map(mapper)
        agreement = reference == mapped

        overall_records.append({
            "scheme": scheme_name,
            "overall_accuracy": float(agreement.mean()),
            "correct_ssus": int(agreement.sum()),
            "total_ssus": int(len(agreement)),
        })

        temporary = pd.DataFrame({
            "psu": data["psu"],
            "agreement": agreement.astype(int),
        })

        by_psu = (
            temporary.groupby("psu", as_index=False)
            .agg(
                correct_ssus=("agreement", "sum"),
                accuracy=("agreement", "mean"),
            )
        )
        by_psu["scheme"] = scheme_name
        psu_records.append(by_psu)

    return (
        pd.DataFrame(overall_records),
        pd.concat(psu_records, ignore_index=True),
    )


def standardized_copy(
    data: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:
    result = data.copy()

    for column in columns:
        standard_deviation = result[column].std(ddof=0)

        if standard_deviation == 0:
            result[f"{column}_z"] = 0.0
        else:
            result[f"{column}_z"] = (
                result[column] - result[column].mean()
            ) / standard_deviation

    return result


def fit_psu_regression(
    psu_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    predictors = [
        "edge_density",
        "forest_share",
        "built_share",
        "grass_share",
        "shrub_share",
    ]

    standardized = standardized_copy(
        psu_metrics,
        predictors,
    )

    formula = "accuracy ~ " + " + ".join(
        f"{predictor}_z" for predictor in predictors
    )

    model = smf.ols(
        formula,
        data=standardized,
    ).fit(cov_type="HC3")

    confidence_intervals = model.conf_int()

    coefficient_table = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.values,
        "robust_standard_error": model.bse.values,
        "z_statistic": model.tvalues.values,
        "p_value": model.pvalues.values,
        "ci_lower": confidence_intervals[0].values,
        "ci_upper": confidence_intervals[1].values,
    })

    influence = model.get_influence()

    influence_table = pd.DataFrame({
        "psu": standardized["psu"],
        "observed_accuracy": standardized["accuracy"],
        "fitted_accuracy": model.fittedvalues,
        "residual": model.resid,
        "studentized_residual": (
            influence.resid_studentized_external
        ),
        "leverage": influence.hat_matrix_diag,
        "cooks_distance": influence.cooks_distance[0],
    })
    influence_table["cooks_threshold"] = (
        4 / len(influence_table)
    )
    influence_table["influential_by_cooks_rule"] = (
        influence_table["cooks_distance"]
        > influence_table["cooks_threshold"]
    )

    model_summary = {
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "aic": float(model.aic),
        "bic": float(model.bic),
        "f_statistic": float(model.fvalue),
        "f_p_value": float(model.f_pvalue),
        "n_psus": int(model.nobs),
    }

    return coefficient_table, model_summary, influence_table


def calculate_loocv_performance(
    psu_metrics: pd.DataFrame,
) -> pd.DataFrame:
    model_definitions = {
        "Shannon only": ["shannon_diversity"],
        "Edge density only": ["edge_density"],
        "Shannon + edge density": [
            "shannon_diversity",
            "edge_density",
        ],
        "Spatial + composition controls": [
            "edge_density",
            "forest_share",
            "built_share",
            "grass_share",
            "shrub_share",
        ],
    }

    target = psu_metrics["accuracy"].to_numpy()
    records = []
    leave_one_out = LeaveOneOut()

    for model_name, predictors in model_definitions.items():
        pipeline = make_pipeline(
            StandardScaler(),
            LinearRegression(),
        )

        predictions = cross_val_predict(
            pipeline,
            psu_metrics[predictors],
            target,
            cv=leave_one_out,
        )

        records.append({
            "model": model_name,
            "predictors": ", ".join(predictors),
            "loocv_mae": mean_absolute_error(
                target,
                predictions,
            ),
            "loocv_rmse": math.sqrt(
                mean_squared_error(target, predictions)
            ),
            "loocv_r_squared": r2_score(
                target,
                predictions,
            ),
        })

    return pd.DataFrame(records)


def validate_dataset_structure(data: pd.DataFrame) -> dict[str, int]:
    psu_sizes = data.groupby("psu").size()
    result = {
        "ssu_count": int(len(data)),
        "psu_count": int(len(psu_sizes)),
        "ssus_per_psu": int(psu_sizes.iloc[0]),
    }

    if result != {"ssu_count": 3600, "psu_count": 36, "ssus_per_psu": 100}:
        raise ValueError(f"Unexpected dataset structure: {result}")
    if not (psu_sizes == 100).all():
        raise ValueError("Every PSU must contain exactly 100 SSUs.")
    return result


def calculate_class_composition(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for class_name in CLASS_ORDER:
        reference_count = int((data["reference_class"] == class_name).sum())
        worldcover_count = int((data["worldcover_class"] == class_name).sum())
        if reference_count == 0 and worldcover_count == 0:
            continue
        records.append({
            "class": class_name,
            "reference_count": reference_count,
            "reference_percentage": 100 * reference_count / len(data),
            "worldcover_count": worldcover_count,
            "worldcover_percentage": 100 * worldcover_count / len(data),
        })
    return pd.DataFrame(records)


def calculate_revised_confusion_outputs(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.crosstab(
        data["reference_class"], data["worldcover_class"]
    ).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
    present_rows = raw.sum(axis=1) > 0
    normalized = raw.loc[present_rows].div(raw.loc[present_rows].sum(axis=1), axis=0) * 100
    records = []
    for class_name in CLASS_ORDER:
        reference_count = int(raw.loc[class_name].sum())
        worldcover_count = int(raw[class_name].sum())
        if reference_count == 0 and worldcover_count == 0:
            continue
        correct = int(raw.loc[class_name, class_name])
        disagreements = raw.loc[class_name].drop(labels=class_name)
        destination = disagreements.idxmax() if reference_count else ""
        destination_count = int(disagreements.max()) if reference_count else 0
        records.append({
            "class": class_name,
            "reference_count": reference_count,
            "worldcover_count": worldcover_count,
            "producers_agreement": correct / reference_count if reference_count else np.nan,
            "users_agreement": correct / worldcover_count if worldcover_count else np.nan,
            "largest_disagreement_destination": destination,
            "largest_disagreement_count": destination_count,
        })
    return raw, normalized, pd.DataFrame(records)


def calculate_built_ssu_woody_neighbors(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    for psu, group in data.groupby("psu"):
        reference = construct_grid(group, "reference_class")
        worldcover = construct_grid(group, "worldcover_class")
        ssu = construct_grid(group, "ssu")
        woody = np.isin(reference, ["forest", "shrub"])
        for row, column in zip(*np.where(reference == "built")):
            neighbors = []
            for row_offset, column_offset in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                next_row = row + row_offset
                next_column = column + column_offset
                if 0 <= next_row < 10 and 0 <= next_column < 10:
                    neighbors.append(bool(woody[next_row, next_column]))
            records.append({
                "psu": psu,
                "ssu": ssu[row, column],
                "valid_four_neighbors": len(neighbors),
                "woody_four_neighbors": int(sum(neighbors)),
                "worldcover_forest": int(worldcover[row, column] == "forest"),
            })
    return pd.DataFrame(records)


def summarize_built_to_forest_by_neighbors(
    built_data: pd.DataFrame,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 20)
    psus = built_data["psu"].drop_duplicates().to_numpy()
    records = []
    for sample_name, sample in [
        ("all reference-built SSUs", built_data),
        ("four valid neighbors only", built_data.loc[built_data["valid_four_neighbors"] == 4]),
    ]:
        for neighbor_count in range(5):
            category = sample.loc[sample["woody_four_neighbors"] == neighbor_count]
            if category.empty:
                continue
            by_psu = category.groupby("psu")["worldcover_forest"].agg(
                observations="size", mapped_as_forest="sum"
            ).reindex(psus, fill_value=0)
            sampled_indices = rng.integers(
                0,
                len(psus),
                size=(config.bootstrap_iterations, len(psus)),
            )
            bootstrap_totals = by_psu["observations"].to_numpy()[sampled_indices].sum(axis=1)
            bootstrap_mapped = by_psu["mapped_as_forest"].to_numpy()[sampled_indices].sum(axis=1)
            valid = bootstrap_totals > 0
            bootstrap_values = bootstrap_mapped[valid] / bootstrap_totals[valid]
            lower, upper = np.quantile(bootstrap_values, [0.025, 0.975])
            records.append({
                "analysis_sample": sample_name,
                "woody_neighbor_count": neighbor_count,
                "reference_built_ssus": int(len(category)),
                "mapped_as_forest": int(category["worldcover_forest"].sum()),
                "raw_proportion_mapped_as_forest": float(category["worldcover_forest"].mean()),
                "psu_cluster_bootstrap_ci_lower": float(lower),
                "psu_cluster_bootstrap_ci_upper": float(upper),
                "bootstrap_resamples": config.bootstrap_iterations,
                "random_seed": config.random_seed,
            })
    return pd.DataFrame(records)


def fit_built_to_forest_models(
    built_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_specs = [
        (
            "primary categorical",
            built_data,
            "worldcover_forest ~ C(woody_four_neighbors, Treatment(reference=0))",
        ),
        (
            "ordinal trend test",
            built_data,
            "worldcover_forest ~ woody_four_neighbors",
        ),
        (
            "categorical sensitivity: four valid neighbors only",
            built_data.loc[built_data["valid_four_neighbors"] == 4],
            "worldcover_forest ~ C(woody_four_neighbors, Treatment(reference=0))",
        ),
        (
            "ordinal trend sensitivity: four valid neighbors only",
            built_data.loc[built_data["valid_four_neighbors"] == 4],
            "worldcover_forest ~ woody_four_neighbors",
        ),
    ]
    records = []
    primary_model = None
    for model_name, model_data, formula in model_specs:
        model = smf.glm(
            formula, data=model_data, family=sm.families.Binomial()
        ).fit(cov_type="cluster", cov_kwds={"groups": model_data["psu"]})
        if model_name == "primary categorical":
            primary_model = model
        confidence = model.conf_int()
        category_counts = model_data["woody_four_neighbors"].value_counts()
        for term in model.params.index:
            neighbor_count = np.nan
            if "[T." in term:
                neighbor_count = int(term.split("[T.")[1].split("]")[0].split(".")[0])
            elif term == "woody_four_neighbors":
                neighbor_count = -1
            records.append({
                "model": model_name,
                "term": term,
                "woody_neighbor_category": neighbor_count,
                "category_observations": (
                    int(category_counts.get(neighbor_count, 0))
                    if np.isfinite(neighbor_count) and neighbor_count >= 0
                    else np.nan
                ),
                "observations": int(model.nobs),
                "psus": int(model_data["psu"].nunique()),
                "odds_ratio": float(np.exp(model.params[term])),
                "odds_ratio_ci_lower": float(np.exp(confidence.loc[term, 0])),
                "odds_ratio_ci_upper": float(np.exp(confidence.loc[term, 1])),
                "p_value": float(model.pvalues[term]),
                "clustered_standard_error": float(model.bse[term]),
                "estimate_note": (
                    "Complete outcome separation; do not interpret this category alone."
                    if neighbor_count == 4
                    else ""
                ),
            })
    prediction_data = pd.DataFrame({"woody_four_neighbors": range(5)})
    prediction = primary_model.get_prediction(prediction_data).summary_frame()
    prediction_table = prediction_data.assign(
        predicted_probability=prediction["mean"].to_numpy(),
        ci_lower=prediction["mean_ci_lower"].to_numpy(),
        ci_upper=prediction["mean_ci_upper"].to_numpy(),
        observations=prediction_data["woody_four_neighbors"].map(
            built_data["woody_four_neighbors"].value_counts()
        ).fillna(0).astype(int),
    )
    return pd.DataFrame(records), prediction_table


def calculate_revised_edge_metrics(
    data: pd.DataFrame,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 30)
    records = []
    for psu, group in data.groupby("psu"):
        grid = construct_grid(group, "reference_class")
        observed, _, _ = calculate_adjacency_metrics(grid)
        flattened = grid.ravel().copy()
        indices = np.argsort(
            rng.random((config.spatial_permutations, flattened.size)), axis=1
        )
        randomized = flattened[indices].reshape(config.spatial_permutations, 10, 10)
        unlike = (
            np.sum(randomized[:, :-1, :] != randomized[:, 1:, :], axis=(1, 2))
            + np.sum(randomized[:, :, :-1] != randomized[:, :, 1:], axis=(1, 2))
        )
        randomized_density = unlike / 180
        expected = float(randomized_density.mean())
        standard_deviation = float(randomized_density.std(ddof=1))
        edge_excess = observed - expected
        records.append({
            "psu": psu,
            "observed_edge_density": observed,
            "expected_edge_density": expected,
            "randomized_edge_density_sd": standard_deviation,
            "edge_excess": edge_excess,
            "edge_z_score": edge_excess / standard_deviation,
            "randomizations": config.spatial_permutations,
            "random_seed": config.random_seed,
        })
    return pd.DataFrame(records)


def calculate_revised_edge_tests(
    psu_metrics: pd.DataFrame,
    edge_metrics: pd.DataFrame,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    combined = psu_metrics.merge(edge_metrics, on="psu", validate="one_to_one")
    metrics = [
        "observed_edge_density", "expected_edge_density", "edge_excess",
        "edge_z_score", "shannon_diversity",
    ]
    rng = np.random.default_rng(config.random_seed + 31)
    records = []
    agreement = combined["accuracy"].to_numpy()
    for metric in metrics:
        values = combined[metric].to_numpy()
        rho = float(spearmanr(values, agreement).statistic)
        lower, upper = bootstrap_spearman_interval(
            values, agreement, config.bootstrap_iterations, rng
        )
        permutation_p = vectorized_permutation_p_value(
            values, agreement, rho, config.permutation_iterations, rng
        )
        records.append({
            "metric": metric,
            "spearman_rho": rho,
            "psu_bootstrap_ci_lower": lower,
            "psu_bootstrap_ci_upper": upper,
            "permutation_p_value": permutation_p,
            "psu_count": len(combined),
            "bootstrap_resamples": config.bootstrap_iterations,
            "permutation_resamples": config.permutation_iterations,
            "random_seed": config.random_seed,
        })
    return pd.DataFrame(records)


def calculate_revised_thematic_sensitivity(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scheme_names = [
        "Exact 10-class", "Broad 5-class", "Vegetation vs. non-vegetation",
        "Built vs. non-built",
    ]
    sensitivity = []
    recoding = []
    for scheme_name in scheme_names:
        mapper = THEMATIC_SCHEMES[scheme_name]
        reference = data["reference_class"].map(mapper)
        worldcover = data["worldcover_class"].map(mapper)
        sensitivity.append({
            "scheme": scheme_name,
            "agreement": float((reference == worldcover).mean()),
            "agreement_percentage": float(100 * (reference == worldcover).mean()),
            "matching_ssus": int((reference == worldcover).sum()),
            "total_ssus": int(len(data)),
        })
        for class_name in CLASS_ORDER:
            recoding.append({
                "scheme": scheme_name,
                "original_class": class_name,
                "recoded_class": mapper(class_name),
            })
    return pd.DataFrame(sensitivity), pd.DataFrame(recoding)


def calculate_case_study_candidates(
    data: pd.DataFrame,
    psu_metrics: pd.DataFrame,
    edge_metrics: pd.DataFrame,
) -> pd.DataFrame:
    disagreements = []
    for psu, group in data.groupby("psu"):
        disagreements.append({
            "psu": psu,
            "built_to_forest_count": int(((group.reference_class == "built") & (group.worldcover_class == "forest")).sum()),
            "shrub_to_forest_count": int(((group.reference_class == "shrub") & (group.worldcover_class == "forest")).sum()),
            "grass_to_forest_count": int(((group.reference_class == "grass") & (group.worldcover_class == "forest")).sum()),
        })
    result = (
        psu_metrics[["psu", "accuracy", "shannon_diversity", "edge_density", "dominant_class"]]
        .rename(columns={"accuracy": "overall_agreement", "dominant_class": "dominant_reference_class"})
        .merge(edge_metrics[["psu", "edge_excess"]], on="psu", validate="one_to_one")
        .merge(pd.DataFrame(disagreements), on="psu", validate="one_to_one")
    )
    result["high_agreement_low_heterogeneity_rank"] = (
        result["overall_agreement"].rank(pct=True)
        + (1 - result["shannon_diversity"].rank(pct=True))
        + (1 - result["edge_density"].rank(pct=True))
    ).rank(ascending=False, method="min").astype(int)
    result["low_agreement_high_heterogeneity_rank"] = (
        (1 - result["overall_agreement"].rank(pct=True))
        + result["shannon_diversity"].rank(pct=True)
        + result["edge_density"].rank(pct=True)
    ).rank(ascending=False, method="min").astype(int)
    result["high_built_to_forest_disagreement_rank"] = result[
        "built_to_forest_count"
    ].rank(ascending=False, method="min").astype(int)
    return result.sort_values("low_agreement_high_heterogeneity_rank")


def save_revised_analysis_figures(
    composition: pd.DataFrame,
    raw_confusion: pd.DataFrame,
    normalized_confusion: pd.DataFrame,
    neighbor_summary: pd.DataFrame,
    predictions: pd.DataFrame,
    psu_metrics: pd.DataFrame,
    edge_metrics: pd.DataFrame,
    edge_tests: pd.DataFrame,
    thematic: pd.DataFrame,
    output_directory: Path,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    classes = composition["class"].str.title()
    positions = np.arange(len(composition))
    figure, axis = plt.subplots(figsize=(11, 7))
    width = 0.4
    reference_bars = axis.bar(positions - width / 2, composition["reference_percentage"], width, label="Reference")
    worldcover_bars = axis.bar(positions + width / 2, composition["worldcover_percentage"], width, label="WorldCover")
    axis.bar_label(reference_bars, fmt="%.1f%%", padding=2, fontsize=8)
    axis.bar_label(worldcover_bars, fmt="%.1f%%", padding=2, fontsize=8)
    axis.set(xticks=positions, xticklabels=classes, ylabel="Percentage of SSUs")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "reference_worldcover_class_composition.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    for matrix, filename, percentage in [
        (normalized_confusion, "confusion_matrix_row_normalized.png", True),
        (raw_confusion.loc[raw_confusion.sum(axis=1) > 0], "confusion_matrix_raw_counts.png", False),
    ]:
        values = matrix.to_numpy()
        figure, axis = plt.subplots(figsize=(11, 8))
        image = axis.imshow(values)
        row_counts = raw_confusion.loc[matrix.index].sum(axis=1)
        axis.set_xticks(np.arange(len(matrix.columns)), labels=[value.title() for value in matrix.columns], rotation=45, ha="right")
        axis.set_yticks(np.arange(len(matrix.index)), labels=[f"{value.title()} (n={row_counts[value]})" for value in matrix.index])
        axis.set_xlabel("WorldCover class")
        axis.set_ylabel("Reference class")
        threshold = values.max() / 2
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                label = f"{values[row, column]:.1f}%" if percentage else str(int(values[row, column]))
                axis.text(column, row, label, ha="center", va="center", fontsize=7, color="white" if values[row, column] > threshold else "black")
        figure.colorbar(image, ax=axis, label="Row percentage" if percentage else "Number of SSUs")
        figure.tight_layout()
        figure.savefig(output_directory / filename, dpi=300, bbox_inches="tight")
        plt.close(figure)

    all_neighbors = neighbor_summary.loc[neighbor_summary["analysis_sample"] == "all reference-built SSUs"]
    figure, axis = plt.subplots(figsize=(9, 6))
    asymmetric_error = np.vstack([
        all_neighbors["raw_proportion_mapped_as_forest"] - all_neighbors["psu_cluster_bootstrap_ci_lower"],
        all_neighbors["psu_cluster_bootstrap_ci_upper"] - all_neighbors["raw_proportion_mapped_as_forest"],
    ])
    axis.errorbar(all_neighbors["woody_neighbor_count"], all_neighbors["raw_proportion_mapped_as_forest"], yerr=asymmetric_error, fmt="o", capsize=4, label="Raw proportion and PSU-bootstrap 95% CI")
    axis.plot(predictions["woody_four_neighbors"], predictions["predicted_probability"], marker="s", label="Categorical-model prediction")
    for row in all_neighbors.itertuples(index=False):
        axis.text(row.woody_neighbor_count, -0.10, f"n={row.reference_built_ssus}", ha="center", transform=axis.get_xaxis_transform())
    axis.set(xlabel="Number of woody four-neighbors", ylabel="Reference-built SSUs mapped as forest", ylim=(0, 1), xticks=range(5))
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_directory / "built_to_forest_by_woody_neighbors_revised.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    combined = psu_metrics.merge(edge_metrics, on="psu")
    edge_result = edge_tests.loc[edge_tests["metric"] == "edge_excess"].iloc[0]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(combined["edge_excess"], combined["accuracy"], s=75)
    axis.set(xlabel="Observed edge density minus randomized expectation", ylabel="WorldCover agreement", title=f"Agreement and composition-adjusted edge excess\nSpearman rho = {edge_result.spearman_rho:.3f}")
    figure.tight_layout()
    figure.savefig(output_directory / "agreement_vs_edge_excess.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 6))
    bars = axis.bar(thematic["scheme"], thematic["agreement_percentage"])
    axis.bar_label(bars, fmt="%.1f%%", padding=3)
    axis.set(xlabel="Class aggregation scheme", ylabel="Agreement (%)", ylim=(0, 105))
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(output_directory / "thematic_sensitivity_revised.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_manuscript_results_summary(
    output_path: Path,
    validation: dict[str, int],
    composition: pd.DataFrame,
    class_metrics: pd.DataFrame,
    neighbor_summary: pd.DataFrame,
    model_results: pd.DataFrame,
    edge_tests: pd.DataFrame,
    thematic: pd.DataFrame,
    config: MonteCarloConfig,
) -> None:
    built = class_metrics.loc[class_metrics["class"] == "built"].iloc[0]
    shrub_metric = class_metrics.loc[class_metrics["class"] == "shrub"].iloc[0]
    grass_metric = class_metrics.loc[class_metrics["class"] == "grass"].iloc[0]
    forest = composition.loc[composition["class"] == "forest"].iloc[0]
    built_composition = composition.loc[composition["class"] == "built"].iloc[0]
    shrub_composition = composition.loc[composition["class"] == "shrub"].iloc[0]
    grass_composition = composition.loc[composition["class"] == "grass"].iloc[0]
    all_neighbors = neighbor_summary.loc[neighbor_summary["analysis_sample"] == "all reference-built SSUs"]
    interior_neighbors = neighbor_summary.loc[neighbor_summary["analysis_sample"] == "four valid neighbors only"]
    categorical = model_results.loc[
        (model_results["model"] == "primary categorical")
        & model_results["woody_neighbor_category"].isin([1, 2, 3])
    ]
    trend = model_results.loc[(model_results["model"] == "ordinal trend test") & (model_results["term"] == "woody_four_neighbors")].iloc[0]
    interior_trend = model_results.loc[(model_results["model"] == "ordinal trend sensitivity: four valid neighbors only") & (model_results["term"] == "woody_four_neighbors")].iloc[0]
    observed_edge = edge_tests.loc[edge_tests["metric"] == "observed_edge_density"].iloc[0]
    expected_edge = edge_tests.loc[edge_tests["metric"] == "expected_edge_density"].iloc[0]
    edge_excess = edge_tests.loc[edge_tests["metric"] == "edge_excess"].iloc[0]
    edge_z = edge_tests.loc[edge_tests["metric"] == "edge_z_score"].iloc[0]
    shannon = edge_tests.loc[edge_tests["metric"] == "shannon_diversity"].iloc[0]
    lines = [
        "# Manuscript results summary", "",
        "## 1. Dataset validation", "",
        f"The analysis included {validation['ssu_count']:,} SSUs in {validation['psu_count']} PSUs, with {validation['ssus_per_psu']} SSUs per PSU. The fixed random seed was {config.random_seed}. Sources: `AaP3Km_WorldCover_2020_sampled.csv`, `AaP3Km_Labeler_v325_session_export.json`, and `reference_worldcover_class_composition.csv`.", "",
        "## 2. Present-day class composition", "",
        f"Forest represented {forest.reference_percentage:.1f}% of reference labels and {forest.worldcover_percentage:.1f}% of WorldCover labels. Built cover represented {built_composition.reference_percentage:.1f}% and {built_composition.worldcover_percentage:.1f}%, shrub represented {shrub_composition.reference_percentage:.1f}% and {shrub_composition.worldcover_percentage:.1f}%, and grass represented {grass_composition.reference_percentage:.1f}% and {grass_composition.worldcover_percentage:.1f}%, respectively. Source: `reference_worldcover_class_composition.csv`.", "",
        "## 3. Confusion-matrix results", "",
        f"Producer's agreement for built cover was {100 * built.producers_agreement:.1f}%. Its largest disagreement destination was {built.largest_disagreement_destination}, involving {int(built.largest_disagreement_count)} SSUs. The largest shrub and grass disagreement destinations were {shrub_metric.largest_disagreement_destination} ({int(shrub_metric.largest_disagreement_count)} SSUs) and {grass_metric.largest_disagreement_destination} ({int(grass_metric.largest_disagreement_count)} SSUs), respectively. Source: `class_agreement_metrics.csv`; full pathways are in `confusion_matrix_row_normalized.csv`.", "",
        "## 4. Local woody-neighbor results", "",
    ]
    for row in all_neighbors.itertuples(index=False):
        lines.append(f"With {row.woody_neighbor_count} woody neighbors, {row.raw_proportion_mapped_as_forest:.1%} of {row.reference_built_ssus} reference-built SSUs were mapped as forest (PSU-bootstrap 95% CI {row.psu_cluster_bootstrap_ci_lower:.1%}–{row.psu_cluster_bootstrap_ci_upper:.1%}). Source: `built_to_forest_by_woody_neighbors.csv`.")
    lines.append("")
    for row in categorical.itertuples(index=False):
        lines.append(f"Relative to zero woody neighbors, the primary categorical model estimated an odds ratio of {row.odds_ratio:.2f} for {int(row.woody_neighbor_category)} woody neighbor(s) (95% CI {row.odds_ratio_ci_lower:.2f}–{row.odds_ratio_ci_upper:.2f}; p={row.p_value:.3g}; n={int(row.category_observations)}). Source: `built_to_forest_clustered_logistic_results.csv`.")
    lines.extend([
        "",
        f"In the secondary ordinal trend test, the odds of a reference-built SSU being mapped as forest increased by a factor of {trend.odds_ratio:.2f} per additional woody neighbor (95% CI {trend.odds_ratio_ci_lower:.2f}–{trend.odds_ratio_ci_upper:.2f}; p={trend.p_value:.3g}). Inference used PSU-clustered standard errors. Source: `built_to_forest_clustered_logistic_results.csv`. The four-neighbor category is not interpreted alone because it contains few observations.", "",
        f"The four-valid-neighbor sensitivity analysis retained {int(interior_neighbors.reference_built_ssus.sum())} reference-built SSUs. Its ordinal trend odds ratio was {interior_trend.odds_ratio:.2f} per additional woody neighbor (95% CI {interior_trend.odds_ratio_ci_lower:.2f}–{interior_trend.odds_ratio_ci_upper:.2f}; p={interior_trend.p_value:.3g}). Sources: `built_to_forest_by_woody_neighbors.csv` and `built_to_forest_clustered_logistic_results.csv`.", "",
        "## 5. PSU heterogeneity results", "",
        f"Agreement declined as Shannon diversity increased (Spearman rho={shannon.spearman_rho:.3f}, PSU-bootstrap 95% CI {shannon.psu_bootstrap_ci_lower:.3f} to {shannon.psu_bootstrap_ci_upper:.3f}; permutation p={shannon.permutation_p_value:.4g}) and as observed edge density increased (rho={observed_edge.spearman_rho:.3f}, 95% CI {observed_edge.psu_bootstrap_ci_lower:.3f} to {observed_edge.psu_bootstrap_ci_upper:.3f}; permutation p={observed_edge.permutation_p_value:.4g}). Source: `composition_adjusted_edge_tests.csv`.", "",
        "PSU-level values and candidate case-study rankings are reported in `psu_case_study_candidates.csv`. Candidate ranks are statistical screening aids and do not select final cases.", "",
        "## 6. Composition-adjusted edge results", "",
        f"Expected edge density based on preserved class counts was associated with agreement (Spearman rho={expected_edge.spearman_rho:.3f}, PSU-bootstrap 95% CI {expected_edge.psu_bootstrap_ci_lower:.3f} to {expected_edge.psu_bootstrap_ci_upper:.3f}; permutation p={expected_edge.permutation_p_value:.4g}). Edge excess was not clearly associated with agreement (rho={edge_excess.spearman_rho:.3f}, 95% CI {edge_excess.psu_bootstrap_ci_lower:.3f} to {edge_excess.psu_bootstrap_ci_upper:.3f}; permutation p={edge_excess.permutation_p_value:.4g}), and neither was the edge z-score (rho={edge_z.spearman_rho:.3f}, 95% CI {edge_z.psu_bootstrap_ci_lower:.3f} to {edge_z.psu_bootstrap_ci_upper:.3f}; permutation p={edge_z.permutation_p_value:.4g}). Source: `composition_adjusted_edge_tests.csv`. Each PSU used {config.spatial_permutations} within-PSU randomizations preserving reference-class counts; details are in `psu_edge_randomization_metrics.csv`.", "",
        "## 7. Thematic sensitivity", "",
    ])
    for row in thematic.itertuples(index=False):
        lines.append(f"{row.scheme} agreement was {row.agreement_percentage:.1f}% ({row.matching_ssus}/{row.total_ssus} SSUs). Source: `thematic_sensitivity_revised.csv`.")
    lines.extend([
        "", "## 8. Limitations", "",
        "The results describe associations and classification agreement, not causation. Neighbor analyses use reference labels to describe local context. PSU-clustered inference accounts for within-PSU dependence, but the analysis contains only 36 PSUs. The four-woody-neighbor category is sparse and exhibited complete outcome separation, so its categorical model estimate should not be interpreted alone. The case-selection table must be checked against aerial imagery and GLOBE photographs before final cases are chosen.",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_revised_analysis(
    paired_csv: Path,
    session_json: Path,
    output_directory: Path,
    config: MonteCarloConfig,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    data = load_analysis_data(paired_csv, session_json)
    validation = validate_dataset_structure(data)
    composition = calculate_class_composition(data)
    raw_confusion, normalized_confusion, class_metrics = calculate_revised_confusion_outputs(data)
    built_data = calculate_built_ssu_woody_neighbors(data)
    neighbor_summary = summarize_built_to_forest_by_neighbors(built_data, config)
    model_results, predictions = fit_built_to_forest_models(built_data)
    psu_metrics = calculate_psu_metrics(data, config)
    edge_metrics = calculate_revised_edge_metrics(data, config)
    edge_tests = calculate_revised_edge_tests(psu_metrics, edge_metrics, config)
    thematic, recoding = calculate_revised_thematic_sensitivity(data)
    candidates = calculate_case_study_candidates(data, psu_metrics, edge_metrics)
    tables = {
        "reference_worldcover_class_composition.csv": composition,
        "confusion_matrix_row_normalized.csv": normalized_confusion,
        "class_agreement_metrics.csv": class_metrics,
        "built_ssu_woody_neighbor_data.csv": built_data,
        "built_to_forest_by_woody_neighbors.csv": neighbor_summary,
        "built_to_forest_clustered_logistic_results.csv": model_results,
        "built_to_forest_predicted_probabilities.csv": predictions,
        "psu_edge_randomization_metrics.csv": edge_metrics,
        "composition_adjusted_edge_tests.csv": edge_tests,
        "thematic_sensitivity_revised.csv": thematic,
        "thematic_class_recoding.csv": recoding,
        "psu_case_study_candidates.csv": candidates,
    }
    for filename, table in tables.items():
        table.to_csv(output_directory / filename, index=filename.startswith("confusion_matrix"))
    raw_confusion.to_csv(output_directory / "confusion_matrix_raw_counts.csv")
    save_revised_analysis_figures(
        composition, raw_confusion, normalized_confusion, neighbor_summary,
        predictions, psu_metrics, edge_metrics, edge_tests, thematic, output_directory,
    )
    write_manuscript_results_summary(
        output_directory / "manuscript_results_summary.md", validation,
        composition, class_metrics, neighbor_summary, model_results,
        edge_tests, thematic, config,
    )
    return {path.name: path for path in output_directory.iterdir() if path.is_file()}


def calculate_composition_difference_intervals(
    data: pd.DataFrame,
    config: MonteCarloConfig,
) -> pd.DataFrame:
    composition = calculate_class_composition(data)
    rng = np.random.default_rng(config.random_seed + 40)
    psus = sorted(data["psu"].unique())
    sampled_indices = rng.integers(
        0, len(psus), size=(config.bootstrap_iterations, len(psus))
    )
    records = []
    for _, row in composition.iterrows():
        class_name = row["class"]
        by_psu = data.assign(
            reference_indicator=(data["reference_class"] == class_name).astype(int),
            worldcover_indicator=(data["worldcover_class"] == class_name).astype(int),
        ).groupby("psu")[["reference_indicator", "worldcover_indicator"]].mean().reindex(psus)
        difference = 100 * (
            by_psu["worldcover_indicator"] - by_psu["reference_indicator"]
        ).to_numpy()
        bootstrap_difference = difference[sampled_indices].mean(axis=1)
        lower, upper = np.quantile(bootstrap_difference, [0.025, 0.975])
        records.append({
            **row.to_dict(),
            "worldcover_minus_reference_percentage_points": row["worldcover_percentage"] - row["reference_percentage"],
            "paired_psu_bootstrap_ci_lower": float(lower),
            "paired_psu_bootstrap_ci_upper": float(upper),
            "bootstrap_resamples": config.bootstrap_iterations,
            "random_seed": config.random_seed,
            "estimand_note": "Percentages of the 3,600 sampled SSUs; not area-weighted AOI estimates.",
        })
    return pd.DataFrame(records)


def calculate_numeric_woody_trend_predictions(
    built_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = smf.glm(
        "worldcover_forest ~ woody_four_neighbors",
        data=built_data,
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": built_data["psu"]})
    prediction_input = pd.DataFrame({"woody_four_neighbors": range(5)})
    prediction = model.get_prediction(prediction_input).summary_frame()
    predictions = prediction_input.assign(
        predicted_probability=prediction["mean"].to_numpy(),
        predicted_ci_lower=prediction["mean_ci_lower"].to_numpy(),
        predicted_ci_upper=prediction["mean_ci_upper"].to_numpy(),
    )
    confidence = model.conf_int()
    results = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.to_numpy(),
        "clustered_standard_error": model.bse.to_numpy(),
        "odds_ratio": np.exp(model.params.to_numpy()),
        "odds_ratio_ci_lower": np.exp(confidence[0].to_numpy()),
        "odds_ratio_ci_upper": np.exp(confidence[1].to_numpy()),
        "p_value": model.pvalues.to_numpy(),
        "observations": int(model.nobs),
        "psus": int(built_data["psu"].nunique()),
    })
    return predictions, results


def calculate_thematic_bootstrap_intervals(
    data: pd.DataFrame,
    config: MonteCarloConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    thematic, crosswalk = calculate_revised_thematic_sensitivity(data)
    rng = np.random.default_rng(config.random_seed + 41)
    psus = sorted(data["psu"].unique())
    sampled_indices = rng.integers(
        0, len(psus), size=(config.bootstrap_iterations, len(psus))
    )
    psu_agreement = {}
    for scheme in thematic["scheme"]:
        mapper = THEMATIC_SCHEMES[scheme]
        temporary = data.assign(
            scheme_agreement=(
                data["reference_class"].map(mapper)
                == data["worldcover_class"].map(mapper)
            ).astype(int)
        )
        psu_agreement[scheme] = temporary.groupby("psu")["scheme_agreement"].mean().reindex(psus).to_numpy()
    exact = psu_agreement["Exact 10-class"]
    records = []
    short_labels = {
        "Exact 10-class": "10 classes",
        "Broad 5-class": "5 classes",
        "Vegetation vs. non-vegetation": "Vegetated / non-vegetated",
        "Built vs. non-built": "Built / non-built",
    }
    for row in thematic.itertuples(index=False):
        values = psu_agreement[row.scheme]
        bootstrap_agreement = values[sampled_indices].mean(axis=1)
        difference = values - exact
        bootstrap_difference = difference[sampled_indices].mean(axis=1)
        agreement_lower, agreement_upper = np.quantile(bootstrap_agreement, [0.025, 0.975])
        difference_lower, difference_upper = np.quantile(bootstrap_difference, [0.025, 0.975])
        records.append({
            "scheme": row.scheme,
            "short_label": short_labels[row.scheme],
            "agreement": row.agreement,
            "agreement_percentage": row.agreement_percentage,
            "psu_bootstrap_ci_lower": 100 * agreement_lower,
            "psu_bootstrap_ci_upper": 100 * agreement_upper,
            "difference_from_ten_class_percentage_points": 100 * difference.mean(),
            "paired_psu_bootstrap_difference_ci_lower": 100 * difference_lower,
            "paired_psu_bootstrap_difference_ci_upper": 100 * difference_upper,
            "matching_ssus": row.matching_ssus,
            "total_ssus": row.total_ssus,
            "bootstrap_resamples": config.bootstrap_iterations,
            "random_seed": config.random_seed,
        })
    return pd.DataFrame(records), crosswalk


def save_publication_figure_4(
    composition: pd.DataFrame,
    raw_confusion: pd.DataFrame,
    normalized_confusion: pd.DataFrame,
    output_directory: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.25, 1.45, 0.85]})
    positions = np.arange(len(composition))
    width = 0.38
    reference = axes[0].bar(positions - width / 2, composition["reference_percentage"], width, color="#4472A8", label="Reference")
    worldcover = axes[0].bar(positions + width / 2, composition["worldcover_percentage"], width, color="#E68632", label="WorldCover")
    lower_error = composition["worldcover_minus_reference_percentage_points"] - composition["paired_psu_bootstrap_ci_lower"]
    upper_error = composition["paired_psu_bootstrap_ci_upper"] - composition["worldcover_minus_reference_percentage_points"]
    axes[0].errorbar(
        positions + width / 2,
        composition["worldcover_percentage"],
        yerr=np.vstack([lower_error, upper_error]),
        fmt="none", ecolor="black", elinewidth=0.8, capsize=2,
        label="95% CI for paired difference",
    )
    axes[0].bar_label(reference, labels=[f"{p:.1f}%\n({n})" for p, n in zip(composition.reference_percentage, composition.reference_count)], fontsize=6.8, padding=2)
    axes[0].bar_label(worldcover, labels=[f"{p:.1f}%\n({n})" for p, n in zip(composition.worldcover_percentage, composition.worldcover_count)], fontsize=6.8, padding=2)
    axes[0].set(xticks=positions, xticklabels=composition["class"].str.title(), ylabel="Sampled SSUs (%)", ylim=(0, 78))
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    axes[0].text(0, -0.28, "Percentages describe sampled SSUs, not area-weighted AOI estimates.", transform=axes[0].transAxes, fontsize=7)

    values = normalized_confusion.to_numpy()
    image = axes[1].imshow(values, vmin=0, vmax=100, cmap="viridis")
    row_counts = raw_confusion.loc[normalized_confusion.index].sum(axis=1)
    axes[1].set_xticks(np.arange(len(normalized_confusion.columns)), labels=[value.title() for value in normalized_confusion.columns], rotation=45, ha="right")
    axes[1].set_yticks(np.arange(len(normalized_confusion.index)), labels=[f"{value.title()} (n={row_counts[value]})" for value in normalized_confusion.index])
    axes[1].set_xlabel("WorldCover class")
    axes[1].set_ylabel("Reference class")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axes[1].text(column, row, f"{values[row, column]:.1f}", ha="center", va="center", fontsize=5.8, color="white" if values[row, column] > 50 else "black")
    colorbar = figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    colorbar.set_label("Percentage within reference class")

    pathways = pd.DataFrame({
        "pathway": ["Built to forest", "Grass to forest", "Shrub to forest"],
        "reference_class": ["built", "grass", "shrub"],
        "worldcover_class": ["forest", "forest", "forest"],
        "count": [int(raw_confusion.loc["built", "forest"]), int(raw_confusion.loc["grass", "forest"]), int(raw_confusion.loc["shrub", "forest"])],
    })
    bars = axes[2].barh(pathways["pathway"], pathways["count"], color="#6B8E73")
    axes[2].invert_yaxis()
    axes[2].bar_label(bars, padding=4)
    axes[2].set_xlabel("Number of sampled SSUs")
    axes[2].spines[["top", "right"]].set_visible(False)
    for label, axis in zip(["A", "B", "C"], axes):
        axis.text(-0.12, 1.04, label, transform=axis.transAxes, fontsize=13, fontweight="bold", va="bottom")
    figure.subplots_adjust(left=0.055, right=0.985, bottom=0.27, top=0.96, wspace=0.38)
    figure.savefig(output_directory / "figure4.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_directory / "pdf" / "figure4.pdf", bbox_inches="tight")
    plt.close(figure)
    return normalized_confusion, pathways


def save_supplementary_figure_s1(
    raw_confusion: pd.DataFrame,
    output_directory: Path,
) -> None:
    matrix = raw_confusion.loc[raw_confusion.sum(axis=1) > 0]
    values = matrix.to_numpy()
    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    image = axis.imshow(values, cmap="viridis")
    axis.set_xticks(np.arange(len(matrix.columns)), labels=[value.title() for value in matrix.columns], rotation=45, ha="right")
    axis.set_yticks(np.arange(len(matrix.index)), labels=[value.title() for value in matrix.index])
    axis.set(xlabel="WorldCover class", ylabel="Reference class")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, str(int(values[row, column])), ha="center", va="center", fontsize=7, color="white" if values[row, column] > values.max() / 2 else "black")
    figure.colorbar(image, ax=axis, label="Number of sampled SSUs")
    figure.tight_layout()
    figure.savefig(output_directory / "supplementary_figure_s1.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_directory / "pdf" / "supplementary_figure_s1.pdf", bbox_inches="tight")
    plt.close(figure)


def save_publication_figure_5(
    neighbor_values: pd.DataFrame,
    psu_values: pd.DataFrame,
    statistics: pd.DataFrame,
    output_directory: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    error = np.vstack([
        neighbor_values["raw_proportion_mapped_as_forest"] - neighbor_values["psu_cluster_bootstrap_ci_lower"],
        neighbor_values["psu_cluster_bootstrap_ci_upper"] - neighbor_values["raw_proportion_mapped_as_forest"],
    ])
    axes[0].errorbar(neighbor_values["woody_neighbor_count"], neighbor_values["raw_proportion_mapped_as_forest"], yerr=error, fmt="o", color="#4472A8", capsize=3, clip_on=False, label="Observed (PSU-bootstrap 95% CI)")
    axes[0].plot(neighbor_values["woody_neighbor_count"], neighbor_values["numeric_trend_predicted_probability"], color="#E68632", marker="s", clip_on=False, label="Numeric logistic trend")
    for row in neighbor_values.itertuples(index=False):
        axes[0].text(row.woody_neighbor_count, -0.14, f"n={row.reference_built_ssus}", ha="center", transform=axes[0].get_xaxis_transform(), fontsize=8)
    axes[0].set(xlabel="Woody four-neighbors", ylabel="Proportion of reference-built SSUs mapped as forest", ylim=(0, 1), xticks=range(5))
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[0].text(0.98, 0.04, "Four-neighbor category: n=5", transform=axes[0].transAxes, ha="right", fontsize=7)

    axes[1].scatter(psu_values["observed_edge_density"], psu_values["agreement"], color="#4472A8", s=34)
    axes[1].set(xlabel="Observed edge density", ylabel="WorldCover agreement", ylim=(0, 1))
    axes[2].scatter(psu_values["edge_excess"], psu_values["agreement"], color="#4472A8", s=34)
    axes[2].axvline(0, color="black", linewidth=0.8, linestyle="--")
    axes[2].set(xlabel="Composition-adjusted edge excess", ylabel="WorldCover agreement", ylim=(0, 1))
    for label, axis in zip(["A", "B", "C"], axes):
        axis.text(-0.12, 1.04, label, transform=axis.transAxes, fontsize=13, fontweight="bold", va="bottom")
        axis.spines[["top", "right"]].set_visible(False)
    figure.subplots_adjust(left=0.065, right=0.985, bottom=0.25, top=0.95, wspace=0.34)
    figure.savefig(output_directory / "figure5.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_directory / "pdf" / "figure5.pdf", bbox_inches="tight")
    plt.close(figure)


def save_publication_figure_6(
    thematic: pd.DataFrame,
    output_directory: Path,
) -> None:
    positions = np.arange(len(thematic))
    error = np.vstack([
        thematic["agreement_percentage"] - thematic["psu_bootstrap_ci_lower"],
        thematic["psu_bootstrap_ci_upper"] - thematic["agreement_percentage"],
    ])
    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    bars = axis.bar(positions, thematic["agreement_percentage"], color="#4472A8", width=0.65)
    axis.errorbar(positions, thematic["agreement_percentage"], yerr=error, fmt="none", ecolor="black", capsize=3)
    axis.bar_label(bars, labels=[f"{value:.1f}%" for value in thematic.agreement_percentage], padding=7)
    for position, row in zip(positions, thematic.itertuples(index=False)):
        if position == 0:
            label = "Reference"
        else:
            label = f"Difference: {row.difference_from_ten_class_percentage_points:+.1f} pp\n95% CI {row.paired_psu_bootstrap_difference_ci_lower:+.1f}, {row.paired_psu_bootstrap_difference_ci_upper:+.1f}"
        axis.text(position, 5, label, ha="center", va="bottom", fontsize=7, color="white" if position else "black")
    axis.set(xticks=positions, xticklabels=thematic["short_label"], ylabel="WorldCover agreement (%)", ylim=(0, 100))
    axis.tick_params(axis="x", rotation=15)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_directory / "figure6.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_directory / "pdf" / "figure6.pdf", bbox_inches="tight")
    plt.close(figure)


def run_publication_figures(
    paired_csv: Path,
    session_json: Path,
    output_directory: Path,
    config: MonteCarloConfig,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "pdf").mkdir(parents=True, exist_ok=True)
    data = load_analysis_data(paired_csv, session_json)
    validate_dataset_structure(data)
    composition = calculate_composition_difference_intervals(data, config)
    raw_confusion, normalized_confusion, _ = calculate_revised_confusion_outputs(data)
    built_data = calculate_built_ssu_woody_neighbors(data)
    neighbor_summary = summarize_built_to_forest_by_neighbors(built_data, config)
    neighbor_summary = neighbor_summary.loc[neighbor_summary["analysis_sample"] == "all reference-built SSUs"].copy()
    numeric_predictions, numeric_model = calculate_numeric_woody_trend_predictions(built_data)
    neighbor_values = neighbor_summary.merge(
        numeric_predictions,
        left_on="woody_neighbor_count",
        right_on="woody_four_neighbors",
        validate="one_to_one",
    ).rename(columns={"predicted_probability": "numeric_trend_predicted_probability"})
    psu_metrics = calculate_psu_metrics(data, config)
    edge_metrics = calculate_revised_edge_metrics(data, config)
    edge_tests = calculate_revised_edge_tests(psu_metrics, edge_metrics, config)
    psu_values = psu_metrics[["psu", "accuracy"]].rename(columns={"accuracy": "agreement"}).merge(edge_metrics, on="psu", validate="one_to_one")
    thematic, crosswalk = calculate_thematic_bootstrap_intervals(data, config)
    observed_test = edge_tests.loc[edge_tests["metric"] == "observed_edge_density"].iloc[0]
    excess_test = edge_tests.loc[edge_tests["metric"] == "edge_excess"].iloc[0]
    trend_result = numeric_model.loc[numeric_model["term"] == "woody_four_neighbors"].iloc[0]
    statistics = pd.DataFrame([
        {"panel": "A", "analysis": "numeric woody-neighbor logistic trend", "estimate": trend_result.odds_ratio, "ci_lower": trend_result.odds_ratio_ci_lower, "ci_upper": trend_result.odds_ratio_ci_upper, "p_value": trend_result.p_value, "statistic": "odds ratio per neighbor"},
        {"panel": "B", "analysis": "agreement vs observed edge density", "estimate": observed_test.spearman_rho, "ci_lower": observed_test.psu_bootstrap_ci_lower, "ci_upper": observed_test.psu_bootstrap_ci_upper, "p_value": observed_test.permutation_p_value, "statistic": "Spearman rho"},
        {"panel": "C", "analysis": "agreement vs edge excess", "estimate": excess_test.spearman_rho, "ci_lower": excess_test.psu_bootstrap_ci_lower, "ci_upper": excess_test.psu_bootstrap_ci_upper, "p_value": excess_test.permutation_p_value, "statistic": "Spearman rho"},
    ])
    edge_diagnostic = pd.DataFrame([{
        "minimum_edge_excess": psu_values["edge_excess"].min(),
        "maximum_edge_excess": psu_values["edge_excess"].max(),
        "negative_psus": int((psu_values["edge_excess"] < 0).sum()),
        "zero_psus": int(np.isclose(psu_values["edge_excess"], 0).sum()),
        "positive_psus": int((psu_values["edge_excess"] > 0).sum()),
        "psu_count": len(psu_values),
    }])
    normalized_for_csv, pathways = save_publication_figure_4(composition, raw_confusion, normalized_confusion, output_directory)
    save_supplementary_figure_s1(raw_confusion, output_directory)
    save_publication_figure_5(neighbor_values, psu_values, statistics, output_directory)
    save_publication_figure_6(thematic, output_directory)
    csv_outputs = {
        "figure4_panel_a_class_composition.csv": composition,
        "figure4_panel_b_confusion_percentages.csv": normalized_for_csv,
        "figure4_panel_c_disagreement_pathways.csv": pathways,
        "supplementary_figure_s1_raw_counts.csv": raw_confusion,
        "figure5_panel_a_woody_neighbors.csv": neighbor_values,
        "figure5_panel_b_psu_observed_edge.csv": psu_values[["psu", "agreement", "observed_edge_density"]],
        "figure5_panel_c_psu_edge_excess.csv": psu_values[["psu", "agreement", "observed_edge_density", "expected_edge_density", "edge_excess", "edge_z_score"]],
        "figure5_statistics.csv": statistics,
        "edge_excess_diagnostic.csv": edge_diagnostic,
        "figure6_thematic_sensitivity.csv": thematic,
        "thematic_class_crosswalk.csv": crosswalk,
    }
    for filename, table in csv_outputs.items():
        table.to_csv(output_directory / filename, index=filename.endswith("confusion_percentages.csv") or filename.endswith("raw_counts.csv"))
    caption_lines = [
        "Figure 5B: Agreement versus observed edge density, "
        f"Spearman rho={observed_test.spearman_rho:.3f}, permutation p={observed_test.permutation_p_value:.4g}.",
        "Figure 5C: Agreement versus composition-adjusted edge excess, "
        f"Spearman rho={excess_test.spearman_rho:.3f}, PSU-bootstrap 95% CI "
        f"{excess_test.psu_bootstrap_ci_lower:.3f} to {excess_test.psu_bootstrap_ci_upper:.3f}, "
        f"permutation p={excess_test.permutation_p_value:.4g}.",
    ]
    (output_directory / "figure5_caption_statistics.txt").write_text("\n".join(caption_lines), encoding="utf-8")
    return {path.name: path for path in output_directory.rglob("*") if path.is_file()}


def save_psu_accuracy_map(
    psu_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))

    points = axis.scatter(
        psu_metrics["center_lon"],
        psu_metrics["center_lat"],
        c=psu_metrics["accuracy"],
        s=260,
    )

    for row in psu_metrics.itertuples(index=False):
        axis.annotate(
            row.psu.replace("PSU-", ""),
            (row.center_lon, row.center_lat),
            ha="center",
            va="center",
            fontsize=8,
        )

    figure.colorbar(
        points,
        ax=axis,
        label="WorldCover agreement",
    )
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.set_title(
        "WorldCover Agreement by Primary Sampling Unit"
    )
    axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_ranked_accuracy_plot(
    psu_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    ranked = psu_metrics.sort_values("accuracy")

    figure, axis = plt.subplots(figsize=(11, 8))
    axis.barh(ranked["psu"], ranked["accuracy"])
    axis.set_xlabel("WorldCover agreement")
    axis.set_ylabel("Primary sampling unit")
    axis.set_title(
        "PSU-Level Accuracy Ranked from Lowest to Highest"
    )
    axis.set_xlim(0, 1)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_scatter_plot(
    psu_metrics: pd.DataFrame,
    x_column: str,
    x_label: str,
    title: str,
    correlation_table: pd.DataFrame,
    output_path: Path,
) -> None:
    result = correlation_table.loc[
        correlation_table["metric"] == x_column
    ].iloc[0]

    figure, axis = plt.subplots(figsize=(9, 7))
    axis.scatter(
        psu_metrics[x_column],
        psu_metrics["accuracy"],
        s=90,
    )

    for row in psu_metrics.itertuples(index=False):
        axis.annotate(
            row.psu.replace("PSU-", ""),
            (getattr(row, x_column), row.accuracy),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7,
        )

    axis.set_xlabel(x_label)
    axis.set_ylabel("WorldCover agreement")
    axis.set_ylim(0, 1.02)
    axis.set_title(
        title
        + "\n"
        + f"Spearman ρ = {result['spearman_rho']:.3f}; "
        + f"permutation p = "
        + f"{result['permutation_p_value']:.3g}"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_thematic_sensitivity_plot(
    sensitivity: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.bar(
        sensitivity["scheme"],
        sensitivity["overall_accuracy"],
    )
    axis.set_ylabel("Overall agreement")
    axis.set_xlabel("Class aggregation scheme")
    axis.set_title(
        "Sensitivity of Apparent Accuracy to Thematic Resolution"
    )
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=30)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_observed_vs_predicted_plot(
    psu_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    predictors = [
        "edge_density",
        "forest_share",
        "built_share",
        "grass_share",
        "shrub_share",
    ]

    pipeline = make_pipeline(
        StandardScaler(),
        LinearRegression(),
    )

    predictions = cross_val_predict(
        pipeline,
        psu_metrics[predictors],
        psu_metrics["accuracy"],
        cv=LeaveOneOut(),
    )

    figure, axis = plt.subplots(figsize=(8, 8))
    axis.scatter(
        psu_metrics["accuracy"],
        predictions,
        s=90,
    )

    for row, prediction in zip(
        psu_metrics.itertuples(index=False),
        predictions,
    ):
        axis.annotate(
            row.psu.replace("PSU-", ""),
            (row.accuracy, prediction),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7,
        )

    axis.plot([0, 1], [0, 1])
    axis.set_xlabel("Observed PSU agreement")
    axis.set_ylabel("Leave-one-PSU-out predicted agreement")
    axis.set_title(
        "Cross-Validated Prediction of PSU-Level Agreement"
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_confusion_matrix_plot(
    confusion: pd.DataFrame,
    output_path: Path,
) -> None:
    values = confusion.to_numpy()
    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(values)

    labels = [class_name.title() for class_name in CLASS_ORDER]
    axis.set_xticks(np.arange(len(labels)))
    axis.set_yticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticklabels(labels)
    axis.set_xlabel("ESA WorldCover 2020 classification")
    axis.set_ylabel("AaP3Km reference classification")
    axis.set_title(
        "Full Ten-Class Confusion Matrix"
    )

    threshold = values.max() / 2

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = int(values[row, column])
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    figure.colorbar(
        image,
        ax=axis,
        label="Number of SSUs",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_summary(
    output_path: Path,
    overall_summary: dict[str, float],
    psu_metrics: pd.DataFrame,
    correlation_table: pd.DataFrame,
    regression_summary: dict[str, float],
    loocv_table: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> None:
    shannon = correlation_table.loc[
        correlation_table["metric"] == "shannon_diversity"
    ].iloc[0]
    edge = correlation_table.loc[
        correlation_table["metric"] == "edge_density"
    ].iloc[0]
    dominance = correlation_table.loc[
        correlation_table["metric"]
        == "dominant_class_share"
    ].iloc[0]

    lowest = psu_metrics.nsmallest(5, "accuracy")
    influential_model = loocv_table.loc[
        loocv_table["model"]
        == "Spatial + composition controls"
    ].iloc[0]

    lines = [
        "JEOGA DETAILED PSU ANALYSIS",
        "=" * 29,
        "",
        "Overall agreement",
        f"- Agreement: {overall_summary['overall_accuracy']:.3%}",
        f"- Cohen's kappa: {overall_summary['cohens_kappa']:.4f}",
        (
            "- Expected chance agreement: "
            f"{overall_summary['expected_chance_agreement']:.3%}"
        ),
        (
            "- PSU-cluster bootstrap 95% CI: "
            f"{overall_summary['cluster_bootstrap_ci_lower']:.3%} "
            "to "
            f"{overall_summary['cluster_bootstrap_ci_upper']:.3%}"
        ),
        (
            "- Standard deviation across PSU accuracies: "
            f"{overall_summary['psu_accuracy_standard_deviation']:.3f}"
        ),
        "",
        "Strongest heterogeneity relationships",
        (
            "- Shannon diversity: "
            f"rho = {shannon['spearman_rho']:.3f}; "
            f"bootstrap 95% CI "
            f"[{shannon['bootstrap_ci_lower']:.3f}, "
            f"{shannon['bootstrap_ci_upper']:.3f}]; "
            f"permutation p = "
            f"{shannon['permutation_p_value']:.4g}"
        ),
        (
            "- Spatial edge density: "
            f"rho = {edge['spearman_rho']:.3f}; "
            f"bootstrap 95% CI "
            f"[{edge['bootstrap_ci_lower']:.3f}, "
            f"{edge['bootstrap_ci_upper']:.3f}]; "
            f"permutation p = "
            f"{edge['permutation_p_value']:.4g}"
        ),
        (
            "- Dominant-class share: "
            f"rho = {dominance['spearman_rho']:.3f}; "
            f"bootstrap 95% CI "
            f"[{dominance['bootstrap_ci_lower']:.3f}, "
            f"{dominance['bootstrap_ci_upper']:.3f}]; "
            f"permutation p = "
            f"{dominance['permutation_p_value']:.4g}"
        ),
        "",
        "PSU-level regression",
        (
            f"- R-squared = {regression_summary['r_squared']:.3f}; "
            f"adjusted R-squared = "
            f"{regression_summary['adjusted_r_squared']:.3f}"
        ),
        (
            "- Leave-one-PSU-out spatial + composition model: "
            f"MAE = {influential_model['loocv_mae']:.3f}; "
            f"RMSE = {influential_model['loocv_rmse']:.3f}; "
            f"R-squared = "
            f"{influential_model['loocv_r_squared']:.3f}"
        ),
        "",
        "Lowest-agreement PSUs",
    ]

    for row in lowest.itertuples(index=False):
        lines.append(
            f"- {row.psu}: {row.accuracy:.0%}; "
            f"Shannon H = {row.shannon_diversity:.3f}; "
            f"edge density = {row.edge_density:.3f}; "
            f"largest mismatch = {row.largest_mismatch} "
            f"({row.largest_mismatch_count})"
        )

    lines.extend([
        "",
        "Thematic-resolution sensitivity",
    ])

    for row in sensitivity.itertuples(index=False):
        lines.append(
            f"- {row.scheme}: {row.overall_accuracy:.3%}"
        )

    lines.extend([
        "",
        "Interpretive caution",
        (
            "- Correlation and regression results are calculated at "
            "the PSU level (n = 36), rather than treating all 3,600 "
            "spatially nested SSUs as independent sites."
        ),
        (
            "- The regression supports the "
            "interpretation that both spatial mixing and class "
            "composition help explain local map agreement, but it "
            "does not establish causation."
        ),
        (
            "- Thematic aggregation is a sensitivity analysis and "
            "must not replace the primary ten-class result."
        ),
    ])

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_analysis(
    paired_csv: Path,
    session_json: Path | None,
    output_directory: Path,
    config: MonteCarloConfig,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    data = load_analysis_data(paired_csv, session_json)

    psu_metrics = calculate_psu_metrics(data, config)
    correlation_table = calculate_correlation_table(
        psu_metrics,
        config,
    )
    overall_summary = cluster_bootstrap_overall_accuracy(
        psu_metrics,
        config,
    )
    overall_summary.update(calculate_kappa_summary(data))
    confusion, class_accuracy = calculate_class_accuracy(data)
    (
        thematic_sensitivity,
        thematic_sensitivity_by_psu,
    ) = calculate_thematic_sensitivity(data)
    (
        regression_coefficients,
        regression_summary,
        influence_diagnostics,
    ) = fit_psu_regression(psu_metrics)
    loocv_performance = calculate_loocv_performance(psu_metrics)

    paths = {
        "psu_metrics": output_directory
        / "psu_metrics_detailed.csv",
        "correlations": output_directory
        / "metric_correlations_bootstrap_permutation.csv",
        "confusion_matrix": output_directory
        / "confusion_matrix_10_class.csv",
        "class_accuracy": output_directory
        / "class_accuracy_metrics.csv",
        "thematic_sensitivity": output_directory
        / "thematic_sensitivity_overall.csv",
        "thematic_sensitivity_by_psu": output_directory
        / "thematic_sensitivity_by_psu.csv",
        "regression_coefficients": output_directory
        / "psu_regression_coefficients_hc3.csv",
        "regression_summary": output_directory
        / "psu_regression_summary.json",
        "influence_diagnostics": output_directory
        / "psu_influence_diagnostics.csv",
        "loocv_performance": output_directory
        / "psu_model_loocv_performance.csv",
        "overall_summary": output_directory
        / "overall_accuracy_cluster_bootstrap.json",
        "text_summary": output_directory
        / "analysis_summary.txt",
        "accuracy_map": output_directory
        / "psu_accuracy_map.png",
        "accuracy_ranking": output_directory
        / "psu_accuracy_ranking.png",
        "shannon_scatter": output_directory
        / "accuracy_vs_shannon_diversity.png",
        "edge_scatter": output_directory
        / "accuracy_vs_spatial_edge_density.png",
        "thematic_plot": output_directory
        / "thematic_sensitivity.png",
        "observed_predicted": output_directory
        / "loocv_observed_vs_predicted.png",
        "confusion_plot": output_directory
        / "confusion_matrix_10_class.png",
    }

    psu_metrics.to_csv(paths["psu_metrics"], index=False)
    correlation_table.to_csv(paths["correlations"], index=False)
    confusion.to_csv(paths["confusion_matrix"])
    class_accuracy.to_csv(paths["class_accuracy"], index=False)
    thematic_sensitivity.to_csv(
        paths["thematic_sensitivity"],
        index=False,
    )
    thematic_sensitivity_by_psu.to_csv(
        paths["thematic_sensitivity_by_psu"],
        index=False,
    )
    regression_coefficients.to_csv(
        paths["regression_coefficients"],
        index=False,
    )
    influence_diagnostics.to_csv(
        paths["influence_diagnostics"],
        index=False,
    )
    loocv_performance.to_csv(
        paths["loocv_performance"],
        index=False,
    )

    paths["regression_summary"].write_text(
        json.dumps(regression_summary, indent=2),
        encoding="utf-8",
    )
    paths["overall_summary"].write_text(
        json.dumps(overall_summary, indent=2),
        encoding="utf-8",
    )

    save_psu_accuracy_map(
        psu_metrics,
        paths["accuracy_map"],
    )
    save_ranked_accuracy_plot(
        psu_metrics,
        paths["accuracy_ranking"],
    )
    save_scatter_plot(
        psu_metrics,
        x_column="shannon_diversity",
        x_label="Reference land-cover heterogeneity "
        "(Shannon diversity)",
        title=(
            "PSU Agreement Declines as Compositional "
            "Heterogeneity Increases"
        ),
        correlation_table=correlation_table,
        output_path=paths["shannon_scatter"],
    )
    save_scatter_plot(
        psu_metrics,
        x_column="edge_density",
        x_label=(
            "Spatial edge density "
            "(proportion of unlike neighboring SSUs)"
        ),
        title=(
            "PSU Agreement Declines as Fine-Scale "
            "Land-Cover Interspersion Increases"
        ),
        correlation_table=correlation_table,
        output_path=paths["edge_scatter"],
    )
    save_thematic_sensitivity_plot(
        thematic_sensitivity,
        paths["thematic_plot"],
    )
    save_observed_vs_predicted_plot(
        psu_metrics,
        paths["observed_predicted"],
    )
    save_confusion_matrix_plot(
        confusion,
        paths["confusion_plot"],
    )
    save_summary(
        paths["text_summary"],
        overall_summary,
        psu_metrics,
        correlation_table,
        regression_summary,
        loocv_performance,
        thematic_sensitivity,
    )

    return paths


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a detailed PSU-level accuracy, heterogeneity, "
            "spatial-configuration, robustness, and exploratory "
            "regression analysis for the AaP3Km–WorldCover data."
        )
    )
    parser.add_argument(
        "--paired-csv",
        type=Path,
        required=True,
        help=(
            "CSV containing psu, ssu, reference_class, and "
            "worldcover_class."
        ),
    )
    parser.add_argument(
        "--session-json",
        type=Path,
        default=None,
        help=(
            "AaP3Km session JSON. Required when the paired CSV "
            "does not contain complete coordinates."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("jeoga_outputs"),
        help="Directory where tables, figures, and summaries are saved.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "--permutation-iterations",
        type=int,
        default=10000,
    )
    parser.add_argument(
        "--spatial-permutations",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=20260801,
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    config = MonteCarloConfig(
        bootstrap_iterations=arguments.bootstrap_iterations,
        permutation_iterations=arguments.permutation_iterations,
        spatial_permutations=arguments.spatial_permutations,
        random_seed=arguments.random_seed,
    )

    paths = run_analysis(
        paired_csv=arguments.paired_csv,
        session_json=arguments.session_json,
        output_directory=arguments.output_dir,
        config=config,
    )

    print("Analysis completed.")
    print(f"Output directory: {arguments.output_dir.resolve()}")

    for name, path in paths.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
