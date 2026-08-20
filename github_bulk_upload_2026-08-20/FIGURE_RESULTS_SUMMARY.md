# Figure Results Summary

## Figure 1
External map/imagery assembly. Current repository has SSU and PSU coordinates but lacks the AOI basemap and GLOBE point/photo assets. Not regenerated.

## Figure 2
Not generated: no matched Landsat imagery or annual NDVI, NBR, or LCMS exports were found.

## Figure 3
Nine representative candidate SSUs were nominated (three per requested category) in `outputs/final_figure_data/figure3_candidate_ssus.csv`. Imagery is required before panel assembly.

## Figure 4
Panel A shows descriptive reference and WorldCover sample proportions across all 3,600 SSUs; no confidence intervals are displayed. The underlying CSV retains PSU-bootstrap intervals. Panel B shows row-normalized agreement pathways. Panel C recomputes the three largest disagreements: built to forest n=530, grass to forest n=338, shrub to forest n=308. These reproduce the current manuscript values.

## Figure 5
Panel A uses 1225 reference-built SSUs. The unadjusted clustered OR is 2.812 (95% CI 2.065-3.830). Panel B: Shannon diversity rho=-0.808, PSU-bootstrap 95% CI -0.915 to -0.610, permutation p=9.999e-05, n=36 PSUs. Panel C: edge excess rho=-0.095, 95% CI -0.480 to 0.289, p=0.5809, n=36. This reproduces the manuscript argument that mixture is associated with agreement while configuration beyond composition is not clearly associated.

## Figure 6
Four principal schemes only. 10 classes: 52.3% (95% CI 45.5%-59.3%); 5 classes: 60.9% (95% CI 55.7%-66.1%); Vegetation / non-vegetation: 75.3% (95% CI 71.4%-79.1%); Built / non-built: 77.8% (95% CI 73.7%-82.1%). Values reproduce the current analysis.

## Figure S1
Raw SSU-count confusion matrix; n=3,600.

## Figure S2
Cluster-robust odds-ratio comparison across the four prespecified built-to-forest models. See `woody_neighbor_model_robustness.csv` for exact estimates.