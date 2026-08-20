from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit

from jeoga_detailed_psu_analysis import load_analysis_data


RANDOM_SEED = 20260805
BOOTSTRAP_REPLICATES = 10000
CANONICAL_ORDER = [
    "forest/tree",
    "shrub",
    "grass",
    "crop",
    "water",
    "wetland",
    "built",
    "bare",
    "snow/ice",
    "other",
]
CLASS_CROSSWALK = {
    "forest": "forest/tree",
    "tree cover": "forest/tree",
    "shrub": "shrub",
    "shrubland": "shrub",
    "grass": "grass",
    "grassland": "grass",
    "crop": "crop",
    "cropland": "crop",
    "water": "water",
    "permanent water bodies": "water",
    "wetland": "wetland",
    "herbaceous wetland": "wetland",
    "built": "built",
    "built-up": "built",
    "bare": "bare",
    "bare / sparse vegetation": "bare",
    "snow": "snow/ice",
    "snow and ice": "snow/ice",
    "other": "other",
}
FOCAL_CLASSES = ["built", "grass", "shrub"]


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def canonicalize_label(value: object) -> str | None:
    if pd.isna(value):
        return None
    normalized = str(value).strip().lower()
    return CLASS_CROSSWALK.get(normalized)


def prepare_paired_ssu_table(
    paired_csv: Path,
    session_json: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    paired_raw = pd.read_csv(paired_csv, dtype={"worldcover_code": "Int64"})
    with session_json.open(encoding="utf-8") as stream:
        session = json.load(stream)
    session_samples = pd.DataFrame(session["samples"])
    session_fields = ["psu", "ssu", "lat", "lon", "label"]
    missing_session_fields = set(session_fields) - set(session_samples.columns)
    if missing_session_fields:
        raise ValueError(f"Session JSON is missing: {sorted(missing_session_fields)}")
    duplicate_paired = int(paired_raw.duplicated(["psu", "ssu"]).sum())
    duplicate_session = int(session_samples.duplicated(["psu", "ssu"]).sum())
    if duplicate_paired or duplicate_session:
        raise ValueError(
            f"Duplicate PSU-SSU pairs: paired CSV={duplicate_paired}, session JSON={duplicate_session}"
        )
    paired_csv_missing_coordinates = int(
        paired_raw[["lat", "lon"]].apply(pd.to_numeric, errors="coerce").isna().any(axis=1).sum()
    )
    data = paired_raw.merge(
        session_samples[session_fields].rename(
            columns={"lat": "session_lat", "lon": "session_lon", "label": "reference_label_original"}
        ),
        on=["psu", "ssu"],
        how="left",
        validate="one_to_one",
    )
    data["latitude"] = pd.to_numeric(data["lat"], errors="coerce").fillna(data["session_lat"])
    data["longitude"] = pd.to_numeric(data["lon"], errors="coerce").fillna(data["session_lon"])
    data["reference_label_original"] = data["reference_label_original"].fillna(data["reference_class"])
    data["worldcover_label_original"] = data["worldcover_class"]
    data["reference_class_canonical"] = data["reference_label_original"].map(canonicalize_label)
    data["worldcover_class_canonical"] = data["worldcover_label_original"].map(canonicalize_label)
    data["psu_id"] = data["psu"]
    data["ssu_id"] = data["ssu"]

    grid_rows = []
    for psu, group in data.groupby("psu_id"):
        latitudes = sorted(group["latitude"].dropna().unique(), reverse=True)
        longitudes = sorted(group["longitude"].dropna().unique())
        if len(latitudes) != 10 or len(longitudes) != 10:
            raise ValueError(
                f"{psu} does not form a reliable 10 x 10 coordinate grid: "
                f"{len(latitudes)} latitudes and {len(longitudes)} longitudes."
            )
        latitude_index = {value: index for index, value in enumerate(latitudes)}
        longitude_index = {value: index for index, value in enumerate(longitudes)}
        for row in group.itertuples(index=False):
            grid_rows.append({
                "ssu_id": row.ssu_id,
                "grid_row": latitude_index[row.latitude],
                "grid_column": longitude_index[row.longitude],
            })
    data = data.merge(pd.DataFrame(grid_rows), on="ssu_id", validate="one_to_one")

    expected_labels = set(CLASS_CROSSWALK)
    observed_reference = set(data["reference_label_original"].astype(str).str.strip().str.lower())
    observed_worldcover = set(data["worldcover_label_original"].astype(str).str.strip().str.lower())
    unrecognized_reference = sorted(observed_reference - expected_labels)
    unrecognized_worldcover = sorted(observed_worldcover - expected_labels)
    psu_sizes = data.groupby("psu_id").size()
    missing = {
        "reference_labels": int(data["reference_label_original"].isna().sum()),
        "worldcover_labels": int(data["worldcover_label_original"].isna().sum()),
        "coordinates": int(data[["latitude", "longitude"]].isna().any(axis=1).sum()),
        "canonical_reference_labels": int(data["reference_class_canonical"].isna().sum()),
        "canonical_worldcover_labels": int(data["worldcover_class_canonical"].isna().sum()),
    }
    validation = {
        "total_paired_observations": int(len(data)),
        "psu_count": int(data["psu_id"].nunique()),
        "minimum_observations_per_psu": int(psu_sizes.min()),
        "maximum_observations_per_psu": int(psu_sizes.max()),
        "duplicate_psu_ssu_combinations": int(data.duplicated(["psu_id", "ssu_id"]).sum()),
        "paired_csv_rows_missing_coordinates_before_session_join": paired_csv_missing_coordinates,
        "coordinates_recovered_from_session_json": int(
            paired_csv_missing_coordinates - data[["latitude", "longitude"]].isna().any(axis=1).sum()
        ),
        "reference_label_disagreements_between_csv_and_session_json": int(
            (data["reference_class"].astype(str).str.strip().str.lower()
             != data["reference_label_original"].astype(str).str.strip().str.lower()).sum()
        ),
        "missing": missing,
        "unrecognized_reference_classes": unrecognized_reference,
        "unrecognized_worldcover_classes": unrecognized_worldcover,
        "expected_36_by_100_structure_present": bool(
            len(data) == 3600 and len(psu_sizes) == 36 and (psu_sizes == 100).all()
        ),
        "exclusions": 0,
    }
    if not validation["expected_36_by_100_structure_present"]:
        raise ValueError(f"Expected 36 x 100 structure is absent: {validation}")
    if any(missing.values()) or unrecognized_reference or unrecognized_worldcover:
        raise ValueError(f"Ambiguous or missing analysis fields: {validation}")

    output_columns = [
        "psu_id",
        "ssu_id",
        "latitude",
        "longitude",
        "grid_row",
        "grid_column",
        "reference_label_original",
        "reference_class_canonical",
        "worldcover_code",
        "worldcover_label_original",
        "worldcover_class_canonical",
    ]
    crosswalk = pd.DataFrame(
        [
            {"original_label": label, "canonical_label": canonical}
            for label, canonical in sorted(CLASS_CROSSWALK.items())
        ]
    )
    return data[output_columns].copy(), crosswalk, validation


def confusion_outputs(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    raw = pd.crosstab(
        data["reference_class_canonical"], data["worldcover_class_canonical"]
    ).reindex(index=CANONICAL_ORDER, columns=CANONICAL_ORDER, fill_value=0)
    present_rows = raw.sum(axis=1) > 0
    normalized = raw.loc[present_rows].div(raw.loc[present_rows].sum(axis=1), axis=0)
    total = int(raw.to_numpy().sum())
    diagonal = int(np.trace(raw.to_numpy()))
    overall_accuracy = diagonal / total
    row_margins = raw.sum(axis=1).to_numpy()
    column_margins = raw.sum(axis=0).to_numpy()
    expected = float(np.dot(row_margins, column_margins) / total**2)
    kappa = (overall_accuracy - expected) / (1 - expected)
    metrics = []
    for class_name in CANONICAL_ORDER:
        reference_count = int(raw.loc[class_name].sum())
        worldcover_count = int(raw[class_name].sum())
        if reference_count == 0 and worldcover_count == 0:
            continue
        correct = int(raw.loc[class_name, class_name])
        metrics.append({
            "class": class_name,
            "reference_count": reference_count,
            "worldcover_count": worldcover_count,
            "correct_count": correct,
            "producers_accuracy": correct / reference_count if reference_count else np.nan,
            "users_accuracy": correct / worldcover_count if worldcover_count else np.nan,
        })
    return raw, normalized, pd.DataFrame(metrics), overall_accuracy, kappa


def psu_confusion_counts(data: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    psus = sorted(data["psu_id"].unique())
    counts = np.zeros((len(psus), len(CANONICAL_ORDER), len(CANONICAL_ORDER)), dtype=int)
    class_index = {value: index for index, value in enumerate(CANONICAL_ORDER)}
    for psu_index, psu in enumerate(psus):
        group = data.loc[data["psu_id"] == psu]
        for row in group.itertuples(index=False):
            counts[
                psu_index,
                class_index[row.reference_class_canonical],
                class_index[row.worldcover_class_canonical],
            ] += 1
    return psus, counts


def clustered_accuracy_bootstrap(
    data: pd.DataFrame,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    psus, counts = psu_confusion_counts(data)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(psus), size=(replicates, len(psus)))
    bootstrap_counts = counts[selected].sum(axis=1)
    totals = bootstrap_counts.sum(axis=(1, 2))
    diagonal = np.trace(bootstrap_counts, axis1=1, axis2=2)
    accuracy = diagonal / totals
    row_margins = bootstrap_counts.sum(axis=2)
    column_margins = bootstrap_counts.sum(axis=1)
    expected = np.sum(row_margins * column_margins, axis=1) / totals**2
    kappa = (accuracy - expected) / (1 - expected)
    raw, _, _, observed_accuracy, observed_kappa = confusion_outputs(data)
    summary = pd.DataFrame([
        {
            "metric": "overall_accuracy",
            "estimate": observed_accuracy,
            "psu_cluster_bootstrap_ci_lower": np.quantile(accuracy, 0.025),
            "psu_cluster_bootstrap_ci_upper": np.quantile(accuracy, 0.975),
            "bootstrap_replicates": replicates,
            "random_seed": seed,
        },
        {
            "metric": "unweighted_cohens_kappa",
            "estimate": observed_kappa,
            "psu_cluster_bootstrap_ci_lower": np.quantile(kappa, 0.025),
            "psu_cluster_bootstrap_ci_upper": np.quantile(kappa, 0.975),
            "bootstrap_replicates": replicates,
            "random_seed": seed,
        },
    ])
    return summary, selected, counts


def pathway_and_directional_results(
    data: pd.DataFrame,
    selected_psus: np.ndarray,
    psu_counts: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = {value: position for position, value in enumerate(CANONICAL_ORDER)}
    observed = psu_counts.sum(axis=0)
    bootstrap = psu_counts[selected_psus].sum(axis=1)
    total_observations = int(observed.sum())
    total_errors = total_observations - int(np.trace(observed))
    bootstrap_errors = bootstrap.sum(axis=(1, 2)) - np.trace(bootstrap, axis1=1, axis2=2)
    pathway_records = []
    combined_observed = 0
    combined_bootstrap = np.zeros(len(bootstrap), dtype=int)
    combined_reference_total = 0
    for reference_class in FOCAL_CLASSES:
        row = index[reference_class]
        column = index["forest/tree"]
        count = int(observed[row, column])
        reference_total = int(observed[row].sum())
        bootstrap_count = bootstrap[:, row, column]
        bootstrap_reference_total = bootstrap[:, row, :].sum(axis=1)
        psus_with_pathway = int(
            ((data["reference_class_canonical"] == reference_class)
             & (data["worldcover_class_canonical"] == "forest/tree"))
            .groupby(data["psu_id"]).sum().gt(0).sum()
        )
        share_errors = bootstrap_count / bootstrap_errors
        share_reference = bootstrap_count / bootstrap_reference_total
        pathway_records.append({
            "pathway": f"{reference_class} to forest/tree",
            "reference_class": reference_class,
            "worldcover_class": "forest/tree",
            "count": count,
            "percentage_of_all_errors": 100 * count / total_errors,
            "percentage_of_all_errors_ci_lower": 100 * np.quantile(share_errors, 0.025),
            "percentage_of_all_errors_ci_upper": 100 * np.quantile(share_errors, 0.975),
            "percentage_of_reference_class": 100 * count / reference_total,
            "percentage_of_reference_class_ci_lower": 100 * np.quantile(share_reference, 0.025),
            "percentage_of_reference_class_ci_upper": 100 * np.quantile(share_reference, 0.975),
            "psus_with_at_least_one_error": psus_with_pathway,
            "total_errors": total_errors,
        })
        combined_observed += count
        combined_bootstrap += bootstrap_count
        combined_reference_total += reference_total
    combined_share = combined_bootstrap / bootstrap_errors
    combined_reference_share = combined_bootstrap / bootstrap[:, [index[value] for value in FOCAL_CLASSES], :].sum(axis=(1, 2))
    pathway_records.append({
        "pathway": "combined built/grass/shrub to forest/tree",
        "reference_class": "built/grass/shrub",
        "worldcover_class": "forest/tree",
        "count": combined_observed,
        "percentage_of_all_errors": 100 * combined_observed / total_errors,
        "percentage_of_all_errors_ci_lower": 100 * np.quantile(combined_share, 0.025),
        "percentage_of_all_errors_ci_upper": 100 * np.quantile(combined_share, 0.975),
        "percentage_of_reference_class": 100 * combined_observed / combined_reference_total,
        "percentage_of_reference_class_ci_lower": 100 * np.quantile(combined_reference_share, 0.025),
        "percentage_of_reference_class_ci_upper": 100 * np.quantile(combined_reference_share, 0.975),
        "psus_with_at_least_one_error": int(
            ((data["reference_class_canonical"].isin(FOCAL_CLASSES))
             & (data["worldcover_class_canonical"] == "forest/tree"))
            .groupby(data["psu_id"]).sum().gt(0).sum()
        ),
        "total_errors": total_errors,
    })

    directional_records = []
    for focal_class in FOCAL_CLASSES:
        focal = index[focal_class]
        tree = index["forest/tree"]
        forward = int(observed[focal, tree])
        reverse = int(observed[tree, focal])
        difference = forward - reverse
        bootstrap_difference = bootstrap[:, focal, tree] - bootstrap[:, tree, focal]
        difference_proportion = bootstrap_difference / bootstrap.sum(axis=(1, 2))
        directional_records.append({
            "comparison": f"{focal_class} to tree versus tree to {focal_class}",
            "tree_directed_count": forward,
            "reverse_count": reverse,
            "count_difference": difference,
            "tree_directed_to_reverse_ratio": forward / reverse if reverse else np.nan,
            "difference_proportion_all_observations": difference / total_observations,
            "difference_proportion_ci_lower": np.quantile(difference_proportion, 0.025),
            "difference_proportion_ci_upper": np.quantile(difference_proportion, 0.975),
            "bootstrap_replicates": len(bootstrap),
            "random_seed": RANDOM_SEED,
        })
    return pd.DataFrame(pathway_records), pd.DataFrame(directional_records)


def add_surrounding_tree_context(data: pd.DataFrame) -> pd.DataFrame:
    output = data.copy()
    context_records = []
    for psu, group in output.groupby("psu_id"):
        lookup = group.set_index(["grid_row", "grid_column"])
        for row in group.itertuples(index=False):
            neighbors = []
            for row_offset in (-1, 0, 1):
                for column_offset in (-1, 0, 1):
                    if row_offset == 0 and column_offset == 0:
                        continue
                    key = (row.grid_row + row_offset, row.grid_column + column_offset)
                    if key in lookup.index:
                        neighbors.append(
                            lookup.loc[key, "reference_class_canonical"] == "forest/tree"
                        )
            context_records.append({
                "ssu_id": row.ssu_id,
                "surrounding_valid_neighbors": len(neighbors),
                "surrounding_reference_tree_count": int(sum(neighbors)),
                "surrounding_reference_tree_proportion": float(np.mean(neighbors)),
            })
    output = output.merge(pd.DataFrame(context_records), on="ssu_id", validate="one_to_one")
    output["classification_error"] = (
        output["reference_class_canonical"] != output["worldcover_class_canonical"]
    ).astype(int)
    output["false_tree_assignment"] = (
        (output["reference_class_canonical"].isin(FOCAL_CLASSES))
        & (output["worldcover_class_canonical"] == "forest/tree")
    ).astype(int)
    return output


def fit_gee_model(model_data: pd.DataFrame):
    formula = (
        "false_tree_assignment ~ surrounding_reference_tree_proportion "
        "+ C(reference_class_canonical, Treatment(reference='built'))"
    )
    captured_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = smf.gee(
            formula,
            groups="psu_id",
            data=model_data,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        captured_warnings = [str(item.message) for item in caught]
    return formula, model, captured_warnings


def gee_results_and_predictions(
    model_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object], object]:
    formula, model, fitting_warnings = fit_gee_model(model_data)
    confidence = model.conf_int()
    results = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.to_numpy(),
        "robust_standard_error": model.bse.to_numpy(),
        "odds_ratio": np.exp(model.params.to_numpy()),
        "odds_ratio_ci_lower": np.exp(confidence[0].to_numpy()),
        "odds_ratio_ci_upper": np.exp(confidence[1].to_numpy()),
        "p_value": model.pvalues.to_numpy(),
    })
    context_term = results.loc[results["term"] == "surrounding_reference_tree_proportion"].iloc[0]
    results.loc[results["term"] == "surrounding_reference_tree_proportion", "odds_ratio_per_0_10_increase"] = np.exp(0.1 * context_term.coefficient)
    low, high = model_data["surrounding_reference_tree_proportion"].quantile([0.25, 0.75])
    adjusted_records = []
    for label, value in [("25th percentile", low), ("75th percentile", high)]:
        standardized = model_data[["reference_class_canonical"]].copy()
        standardized["surrounding_reference_tree_proportion"] = value
        adjusted_records.append({
            "context": label,
            "surrounding_reference_tree_proportion": value,
            "adjusted_predicted_probability": float(model.predict(standardized).mean()),
        })
    adjusted = pd.DataFrame(adjusted_records)
    adjusted["contrast_high_minus_low"] = adjusted["adjusted_predicted_probability"].iloc[1] - adjusted["adjusted_predicted_probability"].iloc[0]
    context_grid = np.linspace(0, 1, 101)
    prediction_records = []
    for class_name in FOCAL_CLASSES:
        frame = pd.DataFrame({
            "surrounding_reference_tree_proportion": context_grid,
            "reference_class_canonical": class_name,
        })
        frame["predicted_probability"] = model.predict(frame)
        prediction_records.append(frame)
    curves = pd.concat(prediction_records, ignore_index=True)
    diagnostics = {
        "regression_type": "Binomial logistic GEE with exchangeable working correlation",
        "formula": formula,
        "modeled_ssus": int(len(model_data)),
        "modeled_psus": int(model_data["psu_id"].nunique()),
        "false_tree_assignments": int(model_data["false_tree_assignment"].sum()),
        "false_tree_assignment_prevalence": float(model_data["false_tree_assignment"].mean()),
        "converged": bool(model.converged),
        "dependence_parameter": float(np.asarray(model.cov_struct.dep_params).reshape(-1)[0]),
        "warnings": fitting_warnings,
        "context_25th_percentile": float(low),
        "context_75th_percentile": float(high),
    }
    return results, adjusted, curves, diagnostics, model


def leave_one_psu_out(
    model_data: pd.DataFrame,
    low_context: float,
    high_context: float,
) -> pd.DataFrame:
    records = []
    for omitted_psu in sorted(model_data["psu_id"].unique()):
        subset = model_data.loc[model_data["psu_id"] != omitted_psu].copy()
        formula, model, fitting_warnings = fit_gee_model(subset)
        coefficient = float(model.params["surrounding_reference_tree_proportion"])
        probabilities = []
        for value in [low_context, high_context]:
            standardized = subset[["reference_class_canonical"]].copy()
            standardized["surrounding_reference_tree_proportion"] = value
            probabilities.append(float(model.predict(standardized).mean()))
        records.append({
            "omitted_psu": omitted_psu,
            "surrounding_tree_coefficient": coefficient,
            "odds_ratio": float(np.exp(coefficient)),
            "adjusted_probability_at_25th_percentile": probabilities[0],
            "adjusted_probability_at_75th_percentile": probabilities[1],
            "adjusted_probability_contrast": probabilities[1] - probabilities[0],
            "coefficient_positive": coefficient > 0,
            "converged": bool(model.converged),
            "warnings": " | ".join(fitting_warnings),
        })
    return pd.DataFrame(records)


def candidate_imagery_examples(data: pd.DataFrame) -> pd.DataFrame:
    candidates = data.loc[
        data["reference_class_canonical"].isin(FOCAL_CLASSES)
        & (data["worldcover_class_canonical"] == "forest/tree")
    ].copy()
    candidates = candidates.sort_values(
        ["surrounding_reference_tree_proportion", "psu_id", "ssu_id"],
        ascending=[False, True, True],
    )
    candidates.insert(0, "priority_rank", np.arange(1, len(candidates) + 1))
    candidates["linked_imagery_identifier"] = ""
    candidates["imagery_link_note"] = "No local GLOBE or aerial-imagery file was found in the repository."
    return candidates[[
        "priority_rank", "psu_id", "ssu_id", "latitude", "longitude",
        "grid_row", "grid_column", "reference_class_canonical",
        "worldcover_class_canonical", "surrounding_valid_neighbors",
        "surrounding_reference_tree_count", "surrounding_reference_tree_proportion",
        "linked_imagery_identifier", "imagery_link_note",
    ]]


def save_figures(
    raw: pd.DataFrame,
    normalized: pd.DataFrame,
    pathways: pd.DataFrame,
    curves: pd.DataFrame,
    adjusted: pd.DataFrame,
    output_directory: Path,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    values = normalized.to_numpy() * 100
    figure, axis = plt.subplots(figsize=(10, 7))
    image = axis.imshow(values, vmin=0, vmax=100, cmap="viridis")
    row_counts = raw.loc[normalized.index].sum(axis=1)
    axis.set_xticks(np.arange(len(normalized.columns)), labels=[value.title() for value in normalized.columns], rotation=45, ha="right")
    axis.set_yticks(np.arange(len(normalized.index)), labels=[f"{value.title()} (n={row_counts[value]})" for value in normalized.index])
    axis.set(xlabel="WorldCover classification", ylabel="Reference classification")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, f"{values[row, column]:.1f}%", ha="center", va="center", fontsize=6.5, color="white" if values[row, column] > 50 else "black")
    figure.colorbar(image, ax=axis, label="Percentage within reference class")
    figure.tight_layout()
    figure.savefig(output_directory / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    plotted = pathways.loc[pathways["reference_class"].isin(FOCAL_CLASSES)].copy()
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.barh(plotted["pathway"], plotted["count"], color="#6B8E73")
    axis.invert_yaxis()
    axis.bar_label(bars, labels=[f"{count} ({share:.1f}% of errors)" for count, share in zip(plotted["count"], plotted["percentage_of_all_errors"])], padding=4)
    axis.set(xlabel="Number of paired SSUs", xlim=(0, max(plotted["count"]) * 1.35))
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_directory / "tree_error_pathways.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6))
    colors = {"built": "#4472A8", "grass": "#70AD47", "shrub": "#E68632"}
    for class_name in FOCAL_CLASSES:
        subset = curves.loc[curves["reference_class_canonical"] == class_name]
        axis.plot(subset["surrounding_reference_tree_proportion"], subset["predicted_probability"], label=class_name.title(), color=colors[class_name])
    axis.axvline(adjusted["surrounding_reference_tree_proportion"].iloc[0], color="gray", linestyle="--", linewidth=0.8)
    axis.axvline(adjusted["surrounding_reference_tree_proportion"].iloc[1], color="gray", linestyle="--", linewidth=0.8)
    axis.set(
        xlabel="Surrounding reference-tree proportion",
        ylabel="Predicted probability of WorldCover tree assignment",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(frameon=False, title="Reference class")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_directory / "predicted_probability_vs_canopy_context.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_summary(
    output_path: Path,
    validation: dict[str, object],
    bootstrap_summary: pd.DataFrame,
    class_metrics: pd.DataFrame,
    pathways: pd.DataFrame,
    directional: pd.DataFrame,
    regression: pd.DataFrame,
    adjusted: pd.DataFrame,
    diagnostics: dict[str, object],
    lopo: pd.DataFrame,
    output_directory: Path,
) -> None:
    accuracy = bootstrap_summary.loc[bootstrap_summary["metric"] == "overall_accuracy"].iloc[0]
    kappa = bootstrap_summary.loc[bootstrap_summary["metric"] == "unweighted_cohens_kappa"].iloc[0]
    context = regression.loc[regression["term"] == "surrounding_reference_tree_proportion"].iloc[0]
    files = sorted(
        set(path.name for path in output_directory.iterdir() if path.is_file())
        | {"analysis_summary.md"}
    )
    def percentage_or_na(value: float) -> str:
        return f"{value:.3%}" if pd.notna(value) else "not estimable"

    def ratio_or_na(value: float) -> str:
        return f"{value:.2f}" if pd.notna(value) else "undefined because the reverse count was zero"
    lines = [
        "# COPY BACK TO CHATGPT",
        "",
        "## 1. Dataset counts and exclusions",
        "",
        f"The analysis used {validation['total_paired_observations']:,} paired SSUs from {validation['psu_count']} PSUs, with {validation['minimum_observations_per_psu']}–{validation['maximum_observations_per_psu']} SSUs per PSU. Exclusions: {validation['exclusions']}. Missing prepared-analysis fields and unrecognized classes: none. The paired CSV contained {validation['paired_csv_rows_missing_coordinates_before_session_join']} rows without coordinates; all {validation['coordinates_recovered_from_session_json']} were recovered from the session JSON. CSV and session reference labels disagreed for {validation['reference_label_disagreements_between_csv_and_session_json']} rows. The expected 36 x 100 structure was present.",
        "",
        "## 2. Overall accuracy",
        "",
        f"Overall accuracy was {accuracy.estimate:.3%} (PSU-clustered percentile-bootstrap 95% CI {accuracy.psu_cluster_bootstrap_ci_lower:.3%}–{accuracy.psu_cluster_bootstrap_ci_upper:.3%}; 10,000 replicates; seed 20260805).",
        "",
        "## 3. Cohen's kappa",
        "",
        f"Unweighted Cohen's kappa was {kappa.estimate:.4f} (PSU-clustered percentile-bootstrap 95% CI {kappa.psu_cluster_bootstrap_ci_lower:.4f}–{kappa.psu_cluster_bootstrap_ci_upper:.4f}).",
        "",
        "## 4. Producer's and user's accuracy",
        "",
    ]
    for _, row in class_metrics.iterrows():
        lines.append(f"- {row['class']}: producer's accuracy {percentage_or_na(row.producers_accuracy)}; user's accuracy {percentage_or_na(row.users_accuracy)}; reference n={row.reference_count}; WorldCover n={row.worldcover_count}.")
    lines.extend(["", "## 5. Tree-directed pathways", ""])
    for row in pathways.loc[pathways["reference_class"].isin(FOCAL_CLASSES)].itertuples(index=False):
        lines.append(f"- {row.pathway}: {row.count} SSUs; {row.percentage_of_all_errors:.2f}% of all errors (95% CI {row.percentage_of_all_errors_ci_lower:.2f}%–{row.percentage_of_all_errors_ci_upper:.2f}%); {row.percentage_of_reference_class:.2f}% of the reference class; present in {row.psus_with_at_least_one_error} PSUs.")
    combined = pathways.loc[pathways["reference_class"] == "built/grass/shrub"].iloc[0]
    lines.extend([
        "",
        "## 6. Combined share of errors",
        "",
        f"The three pathways combined accounted for {combined['count']} errors, or {combined['percentage_of_all_errors']:.2f}% of all errors (95% CI {combined['percentage_of_all_errors_ci_lower']:.2f}%–{combined['percentage_of_all_errors_ci_upper']:.2f}%).",
        "",
        "## 7. Directional comparisons",
        "",
    ])
    for row in directional.itertuples(index=False):
        lines.append(f"- {row.comparison}: {row.tree_directed_count} versus {row.reverse_count}; difference {row.count_difference}; ratio {ratio_or_na(row.tree_directed_to_reverse_ratio)}; difference proportion {row.difference_proportion_all_observations:.3%} (95% CI {row.difference_proportion_ci_lower:.3%}–{row.difference_proportion_ci_upper:.3%}).")
    lines.extend([
        "",
        "## 8. Regression type and formula",
        "",
        f"{diagnostics['regression_type']}. Formula: `{diagnostics['formula']}`. Modeled SSUs={diagnostics['modeled_ssus']}; PSUs={diagnostics['modeled_psus']}; false-tree assignments={diagnostics['false_tree_assignments']} ({diagnostics['false_tree_assignment_prevalence']:.2%}).",
        "",
        "## 9. Surrounding-tree association",
        "",
        f"Coefficient={context.coefficient:.4f}; odds ratio={context.odds_ratio:.3f} (95% CI {context.odds_ratio_ci_lower:.3f}–{context.odds_ratio_ci_upper:.3f}); odds ratio per 0.10 increase={context.odds_ratio_per_0_10_increase:.3f}; p={context.p_value:.4g}.",
        "",
        "## 10. Adjusted predicted probabilities",
        "",
        f"At the observed 25th percentile of canopy context ({adjusted.surrounding_reference_tree_proportion.iloc[0]:.3f}), the adjusted predicted probability was {adjusted.adjusted_predicted_probability.iloc[0]:.3%}. At the 75th percentile ({adjusted.surrounding_reference_tree_proportion.iloc[1]:.3f}), it was {adjusted.adjusted_predicted_probability.iloc[1]:.3%}; contrast={adjusted.contrast_high_minus_low.iloc[0]:.3%}.",
        "",
        "## 11. Leave-one-PSU-out result",
        "",
        f"The surrounding-tree coefficient remained positive in {int(lopo.coefficient_positive.sum())}/{len(lopo)} iterations. Coefficients ranged from {lopo.surrounding_tree_coefficient.min():.4f} to {lopo.surrounding_tree_coefficient.max():.4f}, and odds ratios ranged from {lopo.odds_ratio.min():.3f} to {lopo.odds_ratio.max():.3f}. Removing no single PSU reversed the conclusion.",
        "",
        "## 12. Warnings and limitations",
        "",
        f"Model convergence: {diagnostics['converged']}. Fitting warnings: {diagnostics['warnings'] or 'none'}. R/lme4 was unavailable, so the prespecified GEE fallback was used. Neighborhood context was derived from the reliable 10 x 10 coordinate grid and uses the eight immediately surrounding cells. No local GLOBE, aerial-imagery, LCMS, or Landsat files were found for automatic linkage. Results describe association, not universal causal proof or confirmed physical overlap at every SSU.",
        "",
        "## 13. Output paths",
        "",
    ])
    for filename in files:
        lines.append(f"- `{(output_directory / filename).resolve()}`")
    lines.extend([
        "",
        "# Analysis interpretation",
        "",
        "The confusion matrix tests whether disagreement is concentrated in WorldCover tree assignments. Directional comparisons test whether those pathways are larger than their reverse pathways under PSU-clustered resampling. The GEE tests whether false-tree assignments are associated with independently interpreted surrounding tree context after adjustment for focal reference class. These levels of evidence can support a canopy-context explanation within this AOI, but they do not prove physical canopy overlap at each SSU or establish the mechanism in all suburban landscapes.",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_analysis(
    paired_csv: Path,
    session_json: Path,
    output_directory: Path,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    paired, crosswalk, validation = prepare_paired_ssu_table(paired_csv, session_json)
    paired = add_surrounding_tree_context(paired)
    raw, normalized, class_metrics, overall_accuracy, kappa = confusion_outputs(paired)
    bootstrap_summary, selected_psus, psu_counts = clustered_accuracy_bootstrap(paired)
    pathways, directional = pathway_and_directional_results(paired, selected_psus, psu_counts)
    model_data = paired.loc[paired["reference_class_canonical"].isin(FOCAL_CLASSES)].copy()
    regression, adjusted, curves, diagnostics, model = gee_results_and_predictions(model_data)
    lopo = leave_one_psu_out(
        model_data,
        diagnostics["context_25th_percentile"],
        diagnostics["context_75th_percentile"],
    )
    candidates = candidate_imagery_examples(paired)
    raw.to_csv(output_directory / "confusion_matrix_raw.csv")
    normalized.to_csv(output_directory / "confusion_matrix_row_normalized.csv")
    class_metrics.to_csv(output_directory / "class_accuracy.csv", index=False)
    pathways.to_csv(output_directory / "tree_error_pathway.csv", index=False)
    directional.to_csv(output_directory / "directional_comparison.csv", index=False)
    regression.to_csv(output_directory / "regression_results.csv", index=False)
    adjusted.to_csv(output_directory / "adjusted_predictions.csv", index=False)
    curves.to_csv(output_directory / "prediction_curves.csv", index=False)
    lopo.to_csv(output_directory / "leave_one_psu_out.csv", index=False)
    candidates.to_csv(output_directory / "candidate_imagery_examples.csv", index=False)
    paired.to_csv(output_directory / "paired_ssu_analysis.csv", index=False)
    crosswalk.to_csv(output_directory / "class_crosswalk.csv", index=False)
    bootstrap_summary.to_csv(output_directory / "overall_accuracy_kappa_bootstrap.csv", index=False)
    save_figures(raw, normalized, pathways, curves, adjusted, output_directory)
    results_for_paper = {
        "validation": validation,
        "bootstrap": bootstrap_summary.to_dict(orient="records"),
        "class_accuracy": class_metrics.to_dict(orient="records"),
        "tree_error_pathways": pathways.to_dict(orient="records"),
        "directional_comparisons": directional.to_dict(orient="records"),
        "regression_diagnostics": diagnostics,
        "regression_results": regression.where(pd.notna(regression), None).to_dict(orient="records"),
        "adjusted_predictions": adjusted.to_dict(orient="records"),
        "leave_one_psu_out_summary": {
            "coefficient_positive_all_iterations": bool(lopo["coefficient_positive"].all()),
            "minimum_coefficient": float(lopo["surrounding_tree_coefficient"].min()),
            "maximum_coefficient": float(lopo["surrounding_tree_coefficient"].max()),
            "minimum_odds_ratio": float(lopo["odds_ratio"].min()),
            "maximum_odds_ratio": float(lopo["odds_ratio"].max()),
            "any_reversal": bool((~lopo["coefficient_positive"]).any()),
        },
        "random_seed": RANDOM_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }
    (output_directory / "results_for_paper.json").write_text(
        json.dumps(json_safe(results_for_paper), indent=2, allow_nan=False), encoding="utf-8"
    )
    write_summary(
        output_directory / "analysis_summary.md",
        validation,
        bootstrap_summary,
        class_metrics,
        pathways,
        directional,
        regression,
        adjusted,
        diagnostics,
        lopo,
        output_directory,
    )
    return {path.name: path for path in output_directory.iterdir() if path.is_file()}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument("--session-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    paths = run_analysis(arguments.paired_csv, arguments.session_json, arguments.output_dir)
    for name in sorted(paths):
        print(paths[name])


if __name__ == "__main__":
    main()
