# Final3 batch: S4–S6 + prior-generated cross for all datasets

Run **once** from the OSC checkout:

```bash
cd /fs/scratch/PAS2943/Benson/Projects/EEG-EYE
git pull --ff-only
bash run/fit_nn/submit_final3_s4_s6_cross_prior.sh
```

This schedules **30 Slurm jobs** across Food Equal, Krajbich2010, and Tavares2017:
9 classifier-stage jobs per dataset (DDM4/RACE4/ALL8 × S4/S5/S6), plus
1 prior-generated RACE-Add → pretrained Final3 DDM4 experiment per dataset.

The cross simulation depends on **S4-DDM success** (not S5/S6). S5 depends
on S4 and S6 depends on S5 within each family. Input normalization and
all prior settings are those of Final3; gamma ~ U(0,1). The cross simulates
1,000 accepted participants per dataset, with batch 25 for Food Equal/Krajbich
and 4 for Tavares. S1–S3 and S3-fitted crosses are **not** scheduled.

The script preflights all three datasets and refuses existing S4 checkpoints,
metadata/manifest and prior-cross results. Do not run it twice or while
similar jobs are already pending. This global preflight cannot see pending
Slurm jobs; use `squeue -u "$USER"` to check before submission.

Default GPU limits: S4 100 h/64 G, S5 48 h/32 G,
S6 8 h/32 G, prior cross 12 h/32 G. Override with environment variables
`S4_TIME`, `S5_TIME`, `S6_TIME`, `CROSS_TIME`, corresponding
`*_MEM`, `CROSS_N` and `ACCOUNT`.

Results:
- `outputs/<dataset>_final3/classifier/...`
- `outputs/<dataset>_final3/cross_architecture/generated_aRACE_g__tested_DDM4/formal/seed_20261102/`
- `outputs/<dataset>_final3/slurm/`

If some S4 checkpoints already exist, **do not use this whole-batch script**;
submit missing individual stages/cross jobs manually.
