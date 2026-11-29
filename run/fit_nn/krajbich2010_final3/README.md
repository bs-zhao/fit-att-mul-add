# krajbich2010 Final3 — Complete S1–S6 and two cross-architecture experiments

Final3 differs from Final2 **only by the gamma prior upper bound**: U(0,2) -> **U(0,1)**. Other priors: d=U(0.1,5), a=U(0.5,10), theta=U(0,1), unchanged. Fixed model parameters, 8 model equations, input CSV, normalization (divide v0/v1 by one dataset maximum), BayesFlow version, training budgets, RNG defaults, and all analyses follow Final2. All results isolated in `outputs/krajbich2010_final3/`.

## Submit all S1-S3 (8 parameter models, 24 Slurm jobs)

```bash
bash submit_s1_s3.sh
```

Alternative for only fitted cross: `bash submit_s1_s3_race_add.sh` (3 jobs). Do **not** run both.

## Submit all S4-S6 (DDM4, RACE4, ALL8, 9 jobs)

```bash
bash submit_s4_s6.sh
```

S1-S3 and S4-S6 are independent pipelines. Within each chain Slurm schedules S2 after S1 and S3 after S2; S5 after S4 and S6 after S5. For manual stage submissions: `bash submit.sh s4 three`, then after success `TIME=48:00:00 MEM=32G bash submit.sh s5 three` and `TIME=08:00:00 MEM=32G bash submit.sh s6 three`.

## Cross 1: prior RACE-Add -> Final3 DDM4

Requires completed Final3 S4 DDM4; `python -u cross_race_add_vs_ddm4.py --n 1000 --batch-size 25`. Generator draws d~U(0.1,5), a~U(0.5,10), gamma~U(0,1). Output `outputs/krajbich2010_final3/cross_architecture/generated_aRACE_g__tested_DDM4/formal/seed_20261102/`.

## Cross 2: fitted participant RACE-Add -> Final3 DDM4

Requires both Final3 aRACE_g S3 and S4 DDM4; `python -u cross_s3_fitted_race_add_vs_ddm4.py --repeats 10 --batch-size 10`. For each real participant, use the Final3 S3 joint-posterior parameter means (d, a, gamma), fixed across 10 independent simulated datasets using that participant's actual value and gaze schedule. No Final1/Final2 checkpoint is loaded. Output `outputs/krajbich2010_final3/cross_architecture/S3_fitted_aRACE_g__tested_DDM4/formal/seed_20261126_repeats_10/`.

Use `--dry-run` before the GPU runs. Existing outputs are protected against accidental overwriting. Cross outputs provide per-simulation details and Mul/Add log BF; fitted cross additionally provides per-subject summaries.
