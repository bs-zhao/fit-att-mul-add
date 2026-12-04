# Final2 publication figures: Mul − Add advantage

Run on OSC after completing Final2 S6 and the **paired** RACE-Add cross simulations (DDM4 + RACE4) for all three datasets.

```bash
cd /fs/scratch/PAS2943/Benson/Projects/EEG-EYE
git pull --ff-only
python run/fit_nn/plot_final2_mul_add_advantage.py
```

**Dependencies:** Python 3, numpy, pandas, matplotlib. No BayesFlow, Keras, or GPU required.

**Inputs (each `outputs/<dataset>_final2`):**
- `classifier/aDDM_1__aDDM_2__aDDM_t__aDDM_g/formal/real_data/model_probabilities.csv`
- `classifier/aRACE_1__aRACE_2__aRACE_t__aRACE_g/formal/real_data/model_probabilities.csv`
- `cross_architecture/generated_aRACE_g__tested_DDM4_RACE4/formal/seed_20261102/per_simulation.csv`

**Outputs:** `outputs/final2_mul_add_figures/`
- `figure1_prior_RACEAdd_mul_minus_add.png` / `.svg`
- `figure2_real_data_mul_minus_add.png` / `.svg`
- `figure_data.csv` (all plotted values)

Both figures show three datasets as columns and two measures as rows. Each panel has one bar per classifier (DDM4 and RACE4). **Advantage** is Mul minus Add: zero means equal, positive values favor Mul, and negative values favor Add.

- Top row: `100 × [P(best model is Mul) − P(best model is Add)]`, in percentage points.
- Bottom row: `100 × [mean posterior P(Mul) − mean posterior P(Add)]`, in percentage points.
- Figure 1 also labels the fraction of simulated subjects whose pairwise Mul probability exceeds Add for each classifier.

Usage options:

```bash
python run/fit_nn/plot_final2_mul_add_advantage.py --data-root /some/path/outputs --output-dir /some/path/figures --dpi 300 --formats png svg
```

The script reads the exact CSV outputs, validates columns/probabilities/sample sizes, and raises an explicit exception if any required file is absent. No hard-coded plotted results. SVG labels remain editable in vector editors.
