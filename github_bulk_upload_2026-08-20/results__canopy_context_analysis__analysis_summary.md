# COPY BACK TO CHATGPT

## 1. Dataset counts and exclusions

The analysis used 3,600 paired SSUs from 36 PSUs, with 100–100 SSUs per PSU. Exclusions: 0. Missing prepared-analysis fields and unrecognized classes: none. The paired CSV contained 3600 rows without coordinates; all 3600 were recovered from the session JSON. CSV and session reference labels disagreed for 0 rows. The expected 36 x 100 structure was present.

## 2. Overall accuracy

Overall accuracy was 52.306% (PSU-clustered percentile-bootstrap 95% CI 45.611%–59.583%; 10,000 replicates; seed 20260805).

## 3. Cohen's kappa

Unweighted Cohen's kappa was 0.3196 (PSU-clustered percentile-bootstrap 95% CI 0.2314–0.4053).

## 4. Producer's and user's accuracy

- forest/tree: producer's accuracy 96.056%; user's accuracy 46.579%; reference n=1141; WorldCover n=2353.
- shrub: producer's accuracy 0.000%; user's accuracy not estimable; reference n=524; WorldCover n=0.
- grass: producer's accuracy 31.818%; user's accuracy 43.026%; reference n=572; WorldCover n=423.
- crop: producer's accuracy not estimable; user's accuracy 0.000%; reference n=0; WorldCover n=1.
- water: producer's accuracy 3.390%; user's accuracy 66.667%; reference n=59; WorldCover n=3.
- built: producer's accuracy 48.816%; user's accuracy 77.562%; reference n=1225; WorldCover n=771.
- bare: producer's accuracy 6.494%; user's accuracy 10.204%; reference n=77; WorldCover n=49.
- other: producer's accuracy 0.000%; user's accuracy not estimable; reference n=2; WorldCover n=0.

## 5. Tree-directed pathways

- built to forest/tree: 530 SSUs; 30.87% of all errors (95% CI 24.47%–36.50%); 43.27% of the reference class; present in 26 PSUs.
- grass to forest/tree: 338 SSUs; 19.69% of all errors (95% CI 15.85%–23.18%); 59.09% of the reference class; present in 29 PSUs.
- shrub to forest/tree: 308 SSUs; 17.94% of all errors (95% CI 14.62%–21.14%); 58.78% of the reference class; present in 31 PSUs.

## 6. Combined share of errors

The three pathways combined accounted for 1176 errors, or 68.49% of all errors (95% CI 57.06%–78.16%).

## 7. Directional comparisons

- built to tree versus tree to built: 530 versus 14; difference 516; ratio 37.86; difference proportion 14.333% (95% CI 10.333%–18.251%).
- grass to tree versus tree to grass: 338 versus 30; difference 308; ratio 11.27; difference proportion 8.556% (95% CI 5.861%–11.250%).
- shrub to tree versus tree to shrub: 308 versus 0; difference 308; ratio undefined because the reverse count was zero; difference proportion 8.556% (95% CI 6.222%–11.001%).

## 8. Regression type and formula

Binomial logistic GEE with exchangeable working correlation. Formula: `false_tree_assignment ~ surrounding_reference_tree_proportion + C(reference_class_canonical, Treatment(reference='built'))`. Modeled SSUs=2321; PSUs=36; false-tree assignments=1176 (50.67%).

## 9. Surrounding-tree association

Coefficient=2.0719; odds ratio=7.940 (95% CI 3.243–19.441); odds ratio per 0.10 increase=1.230; p=5.769e-06.

## 10. Adjusted predicted probabilities

At the observed 25th percentile of canopy context (0.000), the adjusted predicted probability was 52.996%. At the 75th percentile (0.200), it was 63.019%; contrast=10.023%.

## 11. Leave-one-PSU-out result

The surrounding-tree coefficient remained positive in 36/36 iterations. Coefficients ranged from 1.8491 to 2.2688, and odds ratios ranged from 6.354 to 9.668. Removing no single PSU reversed the conclusion.

## 12. Warnings and limitations

Model convergence: True. Fitting warnings: none. R/lme4 was unavailable, so the prespecified GEE fallback was used. Neighborhood context was derived from the reliable 10 x 10 coordinate grid and uses the eight immediately surrounding cells. No local GLOBE, aerial-imagery, LCMS, or Landsat files were found for automatic linkage. Results describe association, not universal causal proof or confirmed physical overlap at every SSU.

## 13. Output paths

- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\adjusted_predictions.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\analysis_summary.md`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\candidate_imagery_examples.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\class_accuracy.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\class_crosswalk.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\confusion_matrix.png`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\confusion_matrix_raw.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\confusion_matrix_row_normalized.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\directional_comparison.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\leave_one_psu_out.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\overall_accuracy_kappa_bootstrap.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\paired_ssu_analysis.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\predicted_probability_vs_canopy_context.png`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\prediction_curves.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\regression_results.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\results_for_paper.json`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\tree_error_pathway.csv`
- `C:\Users\meghn\OneDrive\Desktop\sees code\results\canopy_context_analysis\tree_error_pathways.png`

# Analysis interpretation

The confusion matrix tests whether disagreement is concentrated in WorldCover tree assignments. Directional comparisons test whether those pathways are larger than their reverse pathways under PSU-clustered resampling. The GEE tests whether false-tree assignments are associated with independently interpreted surrounding tree context after adjustment for focal reference class. These levels of evidence can support a canopy-context explanation within this AOI, but they do not prove physical canopy overlap at each SSU or establish the mechanism in all suburban landscapes.