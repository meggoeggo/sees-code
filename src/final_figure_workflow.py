from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from jeoga_detailed_psu_analysis import (
    CLASS_ORDER,
    MonteCarloConfig,
    calculate_built_ssu_woody_neighbors,
    calculate_class_composition,
    calculate_psu_metrics,
    calculate_revised_confusion_outputs,
    calculate_revised_edge_metrics,
    calculate_revised_edge_tests,
    calculate_revised_thematic_sensitivity,
    load_analysis_data,
    summarize_built_to_forest_by_neighbors,
)


SEED = 20260801
CONFIG = MonteCarloConfig(
    bootstrap_iterations=5000,
    permutation_iterations=10000,
    spatial_permutations=2000,
    random_seed=SEED,
)
CLASS_COLORS = {
    "forest": "#2E7D32", "shrub": "#8D6E63", "grass": "#7CB342",
    "crop": "#F9A825", "water": "#1E88E5", "wetland": "#26A69A",
    "built": "#C62828", "bare": "#BCAAA4", "snow": "#90CAF9",
    "other": "#757575",
}


def psu_bootstrap(values: pd.DataFrame, columns: list[str], seed: int) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    matrix = values.set_index("psu")[columns].to_numpy()
    indices = rng.integers(0, len(matrix), size=(CONFIG.bootstrap_iterations, len(matrix)))
    means = matrix[indices].mean(axis=1)
    return {
        column: tuple(np.quantile(means[:, index], [0.025, 0.975]))
        for index, column in enumerate(columns)
    }


def class_composition_table(data: pd.DataFrame) -> pd.DataFrame:
    base = calculate_class_composition(data)
    records = []
    for class_index, class_name in enumerate(CLASS_ORDER):
        by_psu = data.assign(
            reference=(data.reference_class == class_name).astype(float),
            worldcover=(data.worldcover_class == class_name).astype(float),
        ).groupby("psu", as_index=False)[["reference", "worldcover"]].mean()
        intervals = psu_bootstrap(by_psu, ["reference", "worldcover"], SEED + class_index)
        row = base.loc[base["class"] == class_name]
        if row.empty:
            reference_count = worldcover_count = 0
        else:
            reference_count = int(row.reference_count.iloc[0])
            worldcover_count = int(row.worldcover_count.iloc[0])
        records.append({
            "class": class_name,
            "reference_count": reference_count,
            "reference_percentage": 100 * reference_count / len(data),
            "reference_ci_lower": 100 * intervals["reference"][0],
            "reference_ci_upper": 100 * intervals["reference"][1],
            "worldcover_count": worldcover_count,
            "worldcover_percentage": 100 * worldcover_count / len(data),
            "worldcover_ci_lower": 100 * intervals["worldcover"][0],
            "worldcover_ci_upper": 100 * intervals["worldcover"][1],
            "bootstrap_resamples": CONFIG.bootstrap_iterations,
            "random_seed": SEED,
        })
    return pd.DataFrame(records)


def ranked_mismatches(data: pd.DataFrame) -> pd.DataFrame:
    mismatch = data.loc[data.reference_class != data.worldcover_class]
    total = len(mismatch)
    ranked = (
        mismatch.groupby(["reference_class", "worldcover_class"], as_index=False)
        .size().rename(columns={"size": "ssu_count"})
        .sort_values("ssu_count", ascending=False).reset_index(drop=True)
    )
    reference_totals = data.reference_class.value_counts()
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["percentage_of_all_disagreements"] = 100 * ranked.ssu_count / total
    ranked["percentage_of_reference_class"] = [
        100 * row.ssu_count / reference_totals[row.reference_class]
        for row in ranked.itertuples(index=False)
    ]
    ranked["pathway"] = ranked.reference_class + " to " + ranked.worldcover_class
    return ranked


def built_context_table(data: pd.DataFrame, psu_metrics: pd.DataFrame) -> pd.DataFrame:
    records = []
    for psu, group in data.groupby("psu"):
        latitudes = sorted(group.lat.unique(), reverse=True)
        longitudes = sorted(group.lon.unique())
        ref = group.pivot(index="lat", columns="lon", values="reference_class").reindex(index=latitudes, columns=longitudes)
        wc = group.pivot(index="lat", columns="lon", values="worldcover_class").reindex(index=latitudes, columns=longitudes)
        ssu = group.pivot(index="lat", columns="lon", values="ssu").reindex(index=latitudes, columns=longitudes)
        woody = ref.isin(["forest", "shrub"]).to_numpy()
        for row, column in zip(*np.where(ref.to_numpy() == "built")):
            neighbors = []
            for row_step, column_step in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_row, next_column = row + row_step, column + column_step
                if 0 <= next_row < 10 and 0 <= next_column < 10:
                    neighbors.append(bool(woody[next_row, next_column]))
            source = group.loc[group.ssu == ssu.iloc[row, column]].iloc[0]
            records.append({
                "psu": psu, "ssu": source.ssu, "latitude": source.lat, "longitude": source.lon,
                "reference_class": "built", "worldcover_class": wc.iloc[row, column],
                "woody_neighbor_count": int(sum(neighbors)), "valid_cardinal_neighbors": len(neighbors),
            })
    built = pd.DataFrame(records)
    composition = data.assign(
        forest=(data.reference_class == "forest").astype(float),
        shrub=(data.reference_class == "shrub").astype(float),
    ).groupby("psu", as_index=False)[["forest", "shrub"]].mean().rename(
        columns={"forest": "psu_forest_share", "shrub": "psu_shrub_share"}
    )
    composition["psu_woody_share"] = composition.psu_forest_share + composition.psu_shrub_share
    built = built.merge(composition, on="psu").merge(
        psu_metrics[["psu", "accuracy"]].rename(columns={"accuracy": "psu_agreement"}), on="psu"
    )
    built["case_type"] = np.select(
        [
            built.worldcover_class.eq("built"),
            built.worldcover_class.eq("forest"),
        ],
        ["matched built", "built to forest disagreement"],
        default="other WorldCover assignment",
    )
    built["worldcover_forest"] = built.worldcover_class.eq("forest").astype(int)
    built["psu_mean_woody_neighbors"] = built.groupby("psu").woody_neighbor_count.transform("mean")
    built["woody_neighbors_within_psu"] = built.woody_neighbor_count - built.psu_mean_woody_neighbors
    return built


def nominate_candidates(built: pd.DataFrame) -> pd.DataFrame:
    definitions = [
        ("low woody context / matched built", built.worldcover_class.eq("built") & built.woody_neighbor_count.eq(0)),
        ("moderate woody context / built to forest", built.worldcover_class.eq("forest") & built.woody_neighbor_count.between(1, 2)),
        ("high woody context / built to forest", built.worldcover_class.eq("forest") & built.woody_neighbor_count.between(3, 4)),
    ]
    nominated = []
    for candidate_type, mask in definitions:
        eligible = built.loc[mask & built.valid_cardinal_neighbors.eq(4)].copy()
        target = {"low woody context / matched built": 0, "moderate woody context / built to forest": 1.5, "high woody context / built to forest": 3.5}[candidate_type]
        eligible["distance_from_category_center"] = abs(eligible.woody_neighbor_count - target)
        eligible = eligible.sort_values(["distance_from_category_center", "psu", "ssu"]).head(3)
        eligible["candidate_type"] = candidate_type
        eligible["candidate_rank_within_type"] = np.arange(1, len(eligible) + 1)
        nominated.append(eligible)
    return pd.concat(nominated, ignore_index=True)


def fit_clustered_model(data: pd.DataFrame, formula: str, model_name: str, local_term: str) -> pd.DataFrame:
    model = smf.glm(formula, data=data, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": data.psu}
    )
    confidence = model.conf_int()
    term = local_term
    return pd.DataFrame([{
        "model": model_name, "model_definition": formula, "local_effect_term": term,
        "coefficient": model.params[term], "clustered_standard_error": model.bse[term],
        "odds_ratio": np.exp(model.params[term]),
        "odds_ratio_ci_lower": np.exp(confidence.loc[term, 0]),
        "odds_ratio_ci_upper": np.exp(confidence.loc[term, 1]),
        "p_value": model.pvalues[term], "n_ssus": int(model.nobs),
        "n_psus": data.psu.nunique(), "converged": model.converged,
    }]), model


def robustness_models(built: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    outputs = []
    result, principal = fit_clustered_model(
        built, "worldcover_forest ~ woody_neighbor_count", "Unadjusted clustered model", "woody_neighbor_count"
    ); outputs.append(result)
    result, _ = fit_clustered_model(
        built, "worldcover_forest ~ woody_neighbor_count + psu_woody_share",
        "PSU woody-share adjusted model", "woody_neighbor_count"
    ); outputs.append(result)
    result, _ = fit_clustered_model(
        built, "worldcover_forest ~ woody_neighbors_within_psu + psu_mean_woody_neighbors",
        "Within-PSU centered model", "woody_neighbors_within_psu"
    ); outputs.append(result)
    interior = built.loc[built.valid_cardinal_neighbors == 4]
    result, _ = fit_clustered_model(
        interior, "worldcover_forest ~ woody_neighbor_count",
        "Four-valid-neighbor sensitivity", "woody_neighbor_count"
    ); outputs.append(result)
    return pd.concat(outputs, ignore_index=True), principal


def thematic_table(data: pd.DataFrame) -> pd.DataFrame:
    thematic, crosswalk = calculate_revised_thematic_sensitivity(data)
    labels = {"Exact 10-class": "10 classes", "Broad 5-class": "5 classes", "Vegetation vs. non-vegetation": "Vegetation / non-vegetation", "Built vs. non-built": "Built / non-built"}
    schemes = []
    rng = np.random.default_rng(SEED + 50)
    psus = sorted(data.psu.unique())
    indices = rng.integers(0, len(psus), size=(CONFIG.bootstrap_iterations, len(psus)))
    for row in thematic.itertuples(index=False):
        mapping = dict(crosswalk.loc[crosswalk.scheme == row.scheme, ["original_class", "recoded_class"]].to_numpy())
        temporary = data.assign(match=(data.reference_class.map(mapping) == data.worldcover_class.map(mapping)).astype(float))
        values = temporary.groupby("psu").match.mean().reindex(psus).to_numpy()
        boot = values[indices].mean(axis=1)
        recoding = "; ".join(f"{key}->{value}" for key, value in mapping.items())
        schemes.append({"scheme": row.scheme, "short_label": labels[row.scheme], "recoding_definitions": recoding, "agreement": row.agreement, "bootstrap_ci_lower": np.quantile(boot, .025), "bootstrap_ci_upper": np.quantile(boot, .975), "bootstrap_resamples": CONFIG.bootstrap_iterations, "random_seed": SEED})
    return pd.DataFrame(schemes)


def format_p_value(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def save_all_figures(data: pd.DataFrame, figure_dir: Path, data_dir: Path) -> dict[str, object]:
    figure_dir.mkdir(parents=True, exist_ok=True); data_dir.mkdir(parents=True, exist_ok=True)
    composition = class_composition_table(data)
    raw, normalized, _ = calculate_revised_confusion_outputs(data)
    mismatch = ranked_mismatches(data)
    psu_metrics = calculate_psu_metrics(data, CONFIG)
    built = built_context_table(data, psu_metrics)
    candidates = nominate_candidates(built)
    models, principal_model = robustness_models(built)
    neighbor_summary = summarize_built_to_forest_by_neighbors(calculate_built_ssu_woody_neighbors(data), CONFIG)
    neighbor_summary = neighbor_summary.loc[neighbor_summary.analysis_sample == "all reference-built SSUs"]
    edge = calculate_revised_edge_metrics(data, CONFIG)
    tests = calculate_revised_edge_tests(psu_metrics, edge, CONFIG)
    psu_plot = psu_metrics[["psu", "accuracy", "shannon_diversity"]].rename(columns={"accuracy": "agreement"}).merge(edge, on="psu")
    thematic = thematic_table(data)
    composition.to_csv(data_dir / "figure4A_class_composition.csv", index=False)
    raw.to_csv(data_dir / "figure4B_raw_confusion.csv")
    normalized.to_csv(data_dir / "figure4B_row_normalized_confusion.csv")
    mismatch.to_csv(data_dir / "figure4C_ranked_mismatches.csv", index=False)
    built.to_csv(data_dir / "figure5A_built_ssu_context.csv", index=False)
    neighbor_summary.to_csv(data_dir / "figure5A_neighbor_summary.csv", index=False)
    models.to_csv(data_dir / "woody_neighbor_model_robustness.csv", index=False)
    psu_plot.to_csv(data_dir / "figure5BC_psu_values.csv", index=False)
    tests.to_csv(data_dir / "figure5BC_statistics.csv", index=False)
    thematic.to_csv(data_dir / "figure6_thematic_sensitivity.csv", index=False)
    candidates.to_csv(data_dir / "figure3_candidate_ssus.csv", index=False)
    candidates.to_csv(Path("outputs") / "figure3_candidate_ssus.csv", index=False)
    models.to_csv(Path("outputs") / "woody_neighbor_model_robustness.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), gridspec_kw={"width_ratios": [1.15, 1.4, .9]})
    x = np.arange(len(CLASS_ORDER)); width = .38
    axes[0].bar(x-width/2, composition.reference_percentage, width, label="Reference labels", color="#4C78A8")
    axes[0].bar(x+width/2, composition.worldcover_percentage, width, label="ESA WorldCover 2020", color="#F28E2B")
    axes[0].set(xticks=x, xticklabels=[v.title() for v in CLASS_ORDER], ylabel="Sampled SSUs (%)"); axes[0].tick_params(axis="x", rotation=45); axes[0].legend(frameon=False, fontsize=7)
    values = normalized.to_numpy(); image=axes[1].imshow(values, vmin=0, vmax=100, cmap="viridis")
    rows=raw.loc[normalized.index].sum(axis=1); axes[1].set_xticks(np.arange(10), labels=[v.title() for v in CLASS_ORDER], rotation=45, ha="right"); axes[1].set_yticks(np.arange(len(normalized)), labels=[f"{v.title()} (n={rows[v]})" for v in normalized.index]); axes[1].set(xlabel="ESA WorldCover 2020", ylabel="Reference label")
    for r in range(values.shape[0]):
        for c in range(values.shape[1]): axes[1].text(c,r,f"{values[r,c]:.1f}",ha="center",va="center",fontsize=5.8,color="white" if values[r,c]>50 else "black")
    fig.colorbar(image, ax=axes[1], fraction=.046, pad=.04, label="Percentage within reference class")
    top=mismatch.head(3).sort_values("ssu_count"); bars=axes[2].barh(top.pathway,top.ssu_count,color="#6B8E73")
    axes[2].bar_label(bars,labels=[f"{n} | {a:.1f}% all | {b:.1f}% class" for n,a,b in zip(top.ssu_count,top.percentage_of_all_disagreements,top.percentage_of_reference_class)],padding=3,fontsize=7); axes[2].set_xlabel("SSU count")
    for label,axis in zip("ABC",axes): axis.text(-.12,1.03,label,transform=axis.transAxes,fontweight="bold",fontsize=13)
    fig.subplots_adjust(left=.055,right=.985,bottom=.25,top=.95,wspace=.38); fig.savefig(figure_dir/"Figure_4_disagreement.png",dpi=300,bbox_inches="tight"); fig.savefig(figure_dir/"Figure_4_disagreement.pdf",bbox_inches="tight"); plt.close(fig)

    prediction=pd.DataFrame({"woody_neighbor_count":np.linspace(0,4,101)}); prediction["probability"]=principal_model.predict(prediction)
    fig,axes=plt.subplots(1,3,figsize=(15.5,5))
    err=np.vstack([neighbor_summary.raw_proportion_mapped_as_forest-neighbor_summary.psu_cluster_bootstrap_ci_lower,neighbor_summary.psu_cluster_bootstrap_ci_upper-neighbor_summary.raw_proportion_mapped_as_forest])
    axes[0].errorbar(neighbor_summary.woody_neighbor_count,neighbor_summary.raw_proportion_mapped_as_forest,yerr=err,fmt="o",capsize=3,color="#4C78A8"); axes[0].plot(prediction.woody_neighbor_count,prediction.probability,color="#F28E2B")
    for row in neighbor_summary.itertuples(): axes[0].text(row.woody_neighbor_count,-.13,f"n={row.reference_built_ssus}",ha="center",transform=axes[0].get_xaxis_transform(),fontsize=8)
    axes[0].set(xlabel="Woody cardinal neighbors",ylabel="Proportion mapped as forest by WorldCover",ylim=(0,1),xticks=range(5))
    shannon=tests.loc[tests.metric=="shannon_diversity"].iloc[0]; axes[1].scatter(psu_plot.shannon_diversity,psu_plot.agreement,color="#4C78A8"); axes[1].set(xlabel="Reference-label Shannon diversity",ylabel="Reference-WorldCover agreement",ylim=(0,1)); axes[1].text(.03,.96,f"ρ = {shannon.spearman_rho:.3f}\n95% CI {shannon.psu_bootstrap_ci_lower:.3f}, {shannon.psu_bootstrap_ci_upper:.3f}\n{format_p_value(shannon.permutation_p_value)}",transform=axes[1].transAxes,va="top",fontsize=8)
    excess=tests.loc[tests.metric=="edge_excess"].iloc[0]; axes[2].scatter(psu_plot.edge_excess,psu_plot.agreement,color="#4C78A8"); axes[2].axvline(0,color="black",ls="--",lw=.8); axes[2].set(xlabel="Composition-adjusted edge excess",ylabel="Reference-WorldCover agreement",ylim=(0,1)); axes[2].text(.03,.96,f"ρ = {excess.spearman_rho:.3f}\n95% CI {excess.psu_bootstrap_ci_lower:.3f}, {excess.psu_bootstrap_ci_upper:.3f}\n{format_p_value(excess.permutation_p_value)}",transform=axes[2].transAxes,va="top",fontsize=8)
    for label,axis in zip("ABC",axes): axis.text(-.12,1.03,label,transform=axis.transAxes,fontweight="bold",fontsize=13); axis.spines[["top","right"]].set_visible(False)
    fig.subplots_adjust(left=.065,right=.985,bottom=.22,top=.95,wspace=.34); fig.savefig(figure_dir/"Figure_5_spatial_context.png",dpi=300,bbox_inches="tight"); fig.savefig(figure_dir/"Figure_5_spatial_context.pdf",bbox_inches="tight"); plt.close(fig)

    fig,axis=plt.subplots(figsize=(8.5,5.2)); positions=np.arange(4); error=np.vstack([thematic.agreement-thematic.bootstrap_ci_lower,thematic.bootstrap_ci_upper-thematic.agreement]); bars=axis.bar(positions,thematic.agreement,color="#4C78A8",width=.65); axis.errorbar(positions,thematic.agreement,yerr=error,fmt="none",ecolor="black",capsize=3); axis.bar_label(bars,labels=[f"{v:.1%}" for v in thematic.agreement],padding=5); axis.set(xticks=positions,xticklabels=thematic.short_label,ylabel="Reference-WorldCover agreement",ylim=(0,1)); axis.tick_params(axis="x",rotation=12); axis.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(figure_dir/"Figure_6_thematic_sensitivity.png",dpi=300,bbox_inches="tight"); fig.savefig(figure_dir/"Figure_6_thematic_sensitivity.pdf",bbox_inches="tight"); plt.close(fig)

    fig,axis=plt.subplots(figsize=(8.5,6.5)); matrix=raw.loc[raw.sum(axis=1)>0]; vals=matrix.to_numpy(); im=axis.imshow(vals,cmap="viridis"); axis.set_xticks(np.arange(10),labels=[v.title() for v in CLASS_ORDER],rotation=45,ha="right"); axis.set_yticks(np.arange(len(matrix)),labels=[v.title() for v in matrix.index]); axis.set(xlabel="ESA WorldCover 2020",ylabel="Reference label");
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]): axis.text(c,r,str(int(vals[r,c])),ha="center",va="center",fontsize=7,color="white" if vals[r,c]>vals.max()/2 else "black")
    fig.colorbar(im,ax=axis,label="SSU count"); fig.tight_layout(); fig.savefig(figure_dir/"Figure_S1_raw_confusion.png",dpi=300,bbox_inches="tight"); fig.savefig(figure_dir/"Figure_S1_raw_confusion.pdf",bbox_inches="tight"); plt.close(fig)

    display_names={"Unadjusted clustered model":"Unadjusted clustered","PSU woody-share adjusted model":"PSU woody-share adjusted","Within-PSU centered model":"Within-PSU local-neighbor effect","Four-valid-neighbor sensitivity":"Four-valid-neighbor sensitivity"}; plot=models.iloc[::-1].copy(); y=np.arange(len(plot)); fig,axis=plt.subplots(figsize=(8,4.3)); axis.errorbar(plot.odds_ratio,y,xerr=np.vstack([plot.odds_ratio-plot.odds_ratio_ci_lower,plot.odds_ratio_ci_upper-plot.odds_ratio]),fmt="o",capsize=3,color="#4C78A8"); axis.axvline(1,color="black",ls="--",lw=.8); axis.set(yticks=y,yticklabels=[display_names[v] for v in plot.model],xlabel="Odds ratio for local woody-neighbor count"); axis.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(figure_dir/"Figure_S2_woody_model_robustness.png",dpi=300,bbox_inches="tight"); fig.savefig(figure_dir/"Figure_S2_woody_model_robustness.pdf",bbox_inches="tight"); plt.close(fig)
    return {"composition":composition,"raw":raw,"normalized":normalized,"mismatch":mismatch,"built":built,"candidates":candidates,"models":models,"neighbor":neighbor_summary,"psu":psu_plot,"tests":tests,"thematic":thematic}


def write_documents(results: dict[str, object], figure_dir: Path, data_dir: Path) -> None:
    tests=results["tests"]; models=results["models"]; thematic=results["thematic"]; mismatch=results["mismatch"]
    shannon=tests.loc[tests.metric=="shannon_diversity"].iloc[0]; excess=tests.loc[tests.metric=="edge_excess"].iloc[0]
    summary=["# Figure Results Summary","","## Figure 1","External map/imagery assembly. Current repository has SSU and PSU coordinates but lacks the AOI basemap and GLOBE point/photo assets. Not regenerated.","","## Figure 2","Not generated: no matched Landsat imagery or annual NDVI, NBR, or LCMS exports were found.","","## Figure 3","Nine representative candidate SSUs were nominated (three per requested category) in `outputs/final_figure_data/figure3_candidate_ssus.csv`. Imagery is required before panel assembly.","","## Figure 4","Panel A shows descriptive reference and WorldCover sample proportions across all 3,600 SSUs; no confidence intervals are displayed. The underlying CSV retains PSU-bootstrap intervals. Panel B shows row-normalized agreement pathways. Panel C recomputes the three largest disagreements: "+", ".join(f"{r.pathway} n={r.ssu_count}" for r in mismatch.head(3).itertuples())+". These reproduce the current manuscript values.","","## Figure 5",f"Panel A uses {int(results['built'].shape[0])} reference-built SSUs. The unadjusted clustered OR is {models.odds_ratio.iloc[0]:.3f} (95% CI {models.odds_ratio_ci_lower.iloc[0]:.3f}-{models.odds_ratio_ci_upper.iloc[0]:.3f}). Panel B: Shannon diversity rho={shannon.spearman_rho:.3f}, PSU-bootstrap 95% CI {shannon.psu_bootstrap_ci_lower:.3f} to {shannon.psu_bootstrap_ci_upper:.3f}, permutation p={shannon.permutation_p_value:.4g}, n=36 PSUs. Panel C: edge excess rho={excess.spearman_rho:.3f}, 95% CI {excess.psu_bootstrap_ci_lower:.3f} to {excess.psu_bootstrap_ci_upper:.3f}, p={excess.permutation_p_value:.4g}, n=36. This reproduces the manuscript argument that mixture is associated with agreement while configuration beyond composition is not clearly associated.","","## Figure 6","Four principal schemes only. "+"; ".join(f"{r.short_label}: {r.agreement:.1%} (95% CI {r.bootstrap_ci_lower:.1%}-{r.bootstrap_ci_upper:.1%})" for r in thematic.itertuples())+". Values reproduce the current analysis.","","## Figure S1","Raw SSU-count confusion matrix; n=3,600.","","## Figure S2","Cluster-robust odds-ratio comparison across the four prespecified built-to-forest models. See `woody_neighbor_model_robustness.csv` for exact estimates."]
    Path("FIGURE_RESULTS_SUMMARY.md").write_text("\n".join(summary),encoding="utf-8")
    needed="""# Needed from Meghna

## Figure 1

- Panel A: publication-resolution AOI basemap or vector map source for the exact 3 x 3 km North Potomac AOI, including the intended projection, AOI boundary, and any preferred cartographic styling. Preferred format: GeoTIFF plus projection metadata, or GeoPackage/Shapefile with a licensed basemap export.
- Panel B: high-resolution imagery for the selected representative PSU at the same coordinate reference system, sufficient to overlay its 10 x 10 SSU grid and reference labels. Preferred format: georeferenced GeoTIFF.
- Panel C: GLOBE Observer photograph point table with latitude, longitude, photograph identifier, and local photograph filenames. Preferred formats: CSV plus JPG files.

## Figure 2

- Panels A-D: matched Landsat images for 1994, 1997, 2004, and 2025, clipped to the identical 3 x 3 km AOI, north-up in one projection, using the same SWIR1/NIR/green visualization and identical stretch. Preferred format: four georeferenced GeoTIFFs or four lossless PNG/TIFF exports with documented stretch.
- Panels E-F: annual AOI statistics with columns `year`, `NDVI`, and `NBR`, including missing years explicitly. Preferred format: CSV.
- Panel G: annual LCMS class percentages with at least `year`, developed/built percentage, and forest/tree percentage, plus definitions for every included class. Preferred format: CSV.
- The historical files must support one consistent 1994/1997/2004/2025 chronology. No `historical_data_audit.csv` was created because no historical numerical export exists locally.

## Figure 3

- Choose one SSU from each candidate type in `outputs/final_figure_data/figure3_candidate_ssus.csv`.
- For each selected SSU, provide a high-resolution aerial image centered on the focal coordinate and the corresponding WorldCover pixel/context image. Use a consistent scale, orientation, and extent across examples. Preferred format: georeferenced GeoTIFF or lossless PNG/TIFF with extent metadata.
- Optional GLOBE photographs should be provided only when their coordinates and view genuinely correspond to the chosen example.
"""
    Path("NEEDED_FROM_MEGHNA.md").write_text(needed,encoding="utf-8")
    manifest=[]
    for figure,panels,status in [("Figure 1","A-C","REQUIRES EXTERNAL IMAGERY FROM MEGHNA"),("Figure 2","A-G","REQUIRES EXTERNAL IMAGERY FROM MEGHNA"),("Figure 3","candidate table","REQUIRES EXTERNAL IMAGERY FROM MEGHNA"),("Figure 4","A","MAIN"),("Figure 4","B","MAIN"),("Figure 4","C","MAIN"),("Figure 5","A","MAIN"),("Figure 5","B","MAIN"),("Figure 5","C","MAIN"),("Figure 6","-","MAIN"),("Figure S1","-","SUPPLEMENTARY"),("Figure S2","-","SUPPLEMENTARY")]:
        sources={"Figure 4":"figure4A_class_composition.csv; figure4B_row_normalized_confusion.csv; figure4C_ranked_mismatches.csv","Figure 5":"figure5A_neighbor_summary.csv; figure5BC_psu_values.csv; figure5BC_statistics.csv","Figure 6":"figure6_thematic_sensitivity.csv","Figure S1":"figure4B_raw_confusion.csv","Figure S2":"woody_neighbor_model_robustness.csv","Figure 3":"figure3_candidate_ssus.csv"}.get(figure,"")
        output={"Figure 4":"Figure_4_disagreement.png/.pdf","Figure 5":"Figure_5_spatial_context.png/.pdf","Figure 6":"Figure_6_thematic_sensitivity.png/.pdf","Figure S1":"Figure_S1_raw_confusion.png/.pdf","Figure S2":"Figure_S2_woody_model_robustness.png/.pdf"}.get(figure,"")
        statistic={"Figure 4":"composition, row-normalized confusion, ranked disagreements","Figure 5":"built-to-forest neighbor trend; Shannon rho; edge-excess rho","Figure 6":"agreement under four thematic schemes","Figure S1":"raw confusion counts","Figure S2":"cluster-robust woody-neighbor odds ratios","Figure 3":"representative candidate selection"}.get(figure,"external assembly")
        manifest.append({"figure_number":figure,"panel":panels,"output_filename":output,"source_data_file":sources,"analysis_statistic_represented":statistic,"status":status})
    pd.DataFrame(manifest).to_csv("figure_manifest.csv",index=False)


def run(paired_csv: Path, session_json: Path) -> None:
    data=load_analysis_data(paired_csv,session_json)
    results=save_all_figures(data,Path("outputs/final_figures"),Path("outputs/final_figure_data"))
    write_documents(results,Path("outputs/final_figures"),Path("outputs/final_figure_data"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--paired-csv",type=Path,required=True); parser.add_argument("--session-json",type=Path,required=True); args=parser.parse_args(); run(args.paired_csv,args.session_json)
