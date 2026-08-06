# North Potomac JEOGA analysis

The analysis is split across three notebooks. Run them in order from the project root:

1. `notebooks/01_agreement.ipynb`
2. `notebooks/02_revised_analysis.ipynb` — composition, confusion, woody neighbors, edge randomization, thematic sensitivity, and PSU case screening
3. `notebooks/03_models_and_sensitivity.ipynb`
4. `notebooks/04_publication_figures.ipynb` — combined manuscript Figures 4–6 and Supplementary Figure S1

The input files are in `data/input`. Tables and figures are written to `outputs` by the notebook that creates them.

Install the Python packages with:

```powershell
python -m pip install -r requirements.txt
```

Agreement is the proportion of matching reference and WorldCover labels.
