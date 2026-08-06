# Manuscript results summary

## 1. Dataset validation

The analysis included 3,600 SSUs in 36 PSUs, with 100 SSUs per PSU. The fixed random seed was 20260801. Sources: `AaP3Km_WorldCover_2020_sampled.csv`, `AaP3Km_Labeler_v325_session_export.json`, and `reference_worldcover_class_composition.csv`.

## 2. Present-day class composition

Forest represented 31.7% of reference labels and 65.4% of WorldCover labels. Built cover represented 34.0% and 21.4%, shrub represented 14.6% and 0.0%, and grass represented 15.9% and 11.8%, respectively. Source: `reference_worldcover_class_composition.csv`.

## 3. Confusion-matrix results

Producer's agreement for built cover was 48.8%. Its largest disagreement destination was forest, involving 530 SSUs. The largest shrub and grass disagreement destinations were forest (308 SSUs) and forest (338 SSUs), respectively. Source: `class_agreement_metrics.csv`; full pathways are in `confusion_matrix_row_normalized.csv`.

## 4. Local woody-neighbor results

With 0 woody neighbors, 21.6% of 532 reference-built SSUs were mapped as forest (PSU-bootstrap 95% CI 12.3%–38.0%). Source: `built_to_forest_by_woody_neighbors.csv`.
With 1 woody neighbors, 52.5% of 425 reference-built SSUs were mapped as forest (PSU-bootstrap 95% CI 37.9%–67.7%). Source: `built_to_forest_by_woody_neighbors.csv`.
With 2 woody neighbors, 69.3% of 212 reference-built SSUs were mapped as forest (PSU-bootstrap 95% CI 57.6%–79.9%). Source: `built_to_forest_by_woody_neighbors.csv`.
With 3 woody neighbors, 78.4% of 51 reference-built SSUs were mapped as forest (PSU-bootstrap 95% CI 63.4%–90.2%). Source: `built_to_forest_by_woody_neighbors.csv`.
With 4 woody neighbors, 100.0% of 5 reference-built SSUs were mapped as forest (PSU-bootstrap 95% CI 100.0%–100.0%). Source: `built_to_forest_by_woody_neighbors.csv`.

Relative to zero woody neighbors, the primary categorical model estimated an odds ratio of 4.00 for 1 woody neighbor(s) (95% CI 2.50–6.41; p=8.1e-09; n=425). Source: `built_to_forest_clustered_logistic_results.csv`.
Relative to zero woody neighbors, the primary categorical model estimated an odds ratio of 8.20 for 2 woody neighbor(s) (95% CI 4.46–15.09; p=1.35e-11; n=212). Source: `built_to_forest_clustered_logistic_results.csv`.
Relative to zero woody neighbors, the primary categorical model estimated an odds ratio of 13.19 for 3 woody neighbor(s) (95% CI 5.27–32.99; p=3.53e-08; n=51). Source: `built_to_forest_clustered_logistic_results.csv`.

In the secondary ordinal trend test, the odds of a reference-built SSU being mapped as forest increased by a factor of 2.81 per additional woody neighbor (95% CI 2.07–3.83; p=5.31e-11). Inference used PSU-clustered standard errors. Source: `built_to_forest_clustered_logistic_results.csv`. The four-neighbor category is not interpreted alone because it contains few observations.

The four-valid-neighbor sensitivity analysis retained 795 reference-built SSUs. Its ordinal trend odds ratio was 2.97 per additional woody neighbor (95% CI 2.01–4.38; p=4.73e-08). Sources: `built_to_forest_by_woody_neighbors.csv` and `built_to_forest_clustered_logistic_results.csv`.

## 5. PSU heterogeneity results

Agreement declined as Shannon diversity increased (Spearman rho=-0.808, PSU-bootstrap 95% CI -0.915 to -0.610; permutation p=9.999e-05) and as observed edge density increased (rho=-0.846, 95% CI -0.945 to -0.660; permutation p=9.999e-05). Source: `composition_adjusted_edge_tests.csv`.

PSU-level values and candidate case-study rankings are reported in `psu_case_study_candidates.csv`. Candidate ranks are statistical screening aids and do not select final cases.

## 6. Composition-adjusted edge results

Expected edge density based on preserved class counts was associated with agreement (Spearman rho=-0.832, PSU-bootstrap 95% CI -0.930 to -0.647; permutation p=9.999e-05). Edge excess was not clearly associated with agreement (rho=-0.095, 95% CI -0.480 to 0.289; permutation p=0.5809), and neither was the edge z-score (rho=-0.237, 95% CI -0.604 to 0.149; permutation p=0.1682). Source: `composition_adjusted_edge_tests.csv`. Each PSU used 2000 within-PSU randomizations preserving reference-class counts; details are in `psu_edge_randomization_metrics.csv`.

## 7. Thematic sensitivity

Exact 10-class agreement was 52.3% (1883/3600 SSUs). Source: `thematic_sensitivity_revised.csv`.
Broad 5-class agreement was 60.9% (2191/3600 SSUs). Source: `thematic_sensitivity_revised.csv`.
Vegetation vs. non-vegetation agreement was 75.3% (2710/3600 SSUs). Source: `thematic_sensitivity_revised.csv`.
Built vs. non-built agreement was 77.8% (2800/3600 SSUs). Source: `thematic_sensitivity_revised.csv`.

## 8. Limitations

The results describe associations and classification agreement, not causation. Neighbor analyses use reference labels to describe local context. PSU-clustered inference accounts for within-PSU dependence, but the analysis contains only 36 PSUs. The four-woody-neighbor category is sparse and exhibited complete outcome separation, so its categorical model estimate should not be interpreted alone. The case-selection table must be checked against aerial imagery and GLOBE photographs before final cases are chosen.