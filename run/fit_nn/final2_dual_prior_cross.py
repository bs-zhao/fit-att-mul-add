"""Final2 RACE-Add prior simulation, evaluated by BOTH DDM4 and RACE4.

Samples are shared across classifiers within each run. Prior DDM-only results,
when present, are verified against the regenerated DDM predictions and parameters.
Never alters existing classifiers or historical cross directories.
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["ATT_BF_VALUE_NORMALIZATION"] = "dataset_max"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from unified_final2 import DATASETS, PRIORS, PROFILE, install, audit_experiment

FAMILIES = {
    "DDM": ["aDDM_1", "aDDM_2", "aDDM_t", "aDDM_g"],
    "RACE": ["aRACE_1", "aRACE_2", "aRACE_t", "aRACE_g"],
}
LABELS = ("NoAtt", "AttOnly", "Mul", "Add")
GENERATOR = "aRACE_g"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261102)
    p.add_argument("--mode", choices=("formal", "test"), default="formal")
    p.add_argument("--verify-existing-ddm", choices=("auto", "required", "off"), default="auto")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.n < 1 or a.batch_size < 1 or a.seed < 0:
        p.error("n and batch-size must be positive; seed nonnegative")
    return a


def evaluate(argv=None):
    a = arguments(argv)
    import numpy as np
    import pandas as pd

    input_path = a.input or ROOT / "data" / a.dataset / "trial_eye.csv"
    output = a.output or ROOT / "outputs" / (a.dataset + "_final2")
    upstream = HERE / (a.dataset + "_bf")
    sys.path.insert(0, str(upstream))
    source = importlib.import_module("_shared.data")
    install(source.unified_g2)
    ex = source.Experiment(input_path, unified=True)
    audit = audit_experiment(ex)

    classifier_dirs = {
        k: output / "classifier" / "__".join(models) / a.mode
        for k, models in FAMILIES.items()
    }
    dest = (output / "cross_architecture" /
            "generated_aRACE_g__tested_DDM4_RACE4" / a.mode / f"seed_{a.seed}")
    old_file = (output / "cross_architecture" /
                "generated_aRACE_g__tested_DDM4" / a.mode /
                f"seed_{a.seed}" / "per_simulation.csv")
    print("[FINAL2 DUAL CROSS PREFLIGHT]", json.dumps({
        "dataset": a.dataset, "n": a.n, "batch_size": a.batch_size,
        "seed": a.seed, "profile": PROFILE, "priors": PRIORS,
        "audit": audit, "classifiers": {k: str(v) for k, v in classifier_dirs.items()},
        "destination": str(dest), "existing_ddm": str(old_file),
        "verify_existing_ddm": a.verify_existing_ddm,
    }, indent=2), flush=True)
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing cross directory: {dest}")
    if a.verify_existing_ddm == "required" and not old_file.is_file():
        raise FileNotFoundError(f"Expected existing DDM-only simulation: {old_file}")
    if a.dry_run:
        return

    from _shared.common import bf, keras, environment, dump
    from experiments.race_add_cross_architecture import classify

    for family, path in classifier_dirs.items():
        if not (path / "best.keras").is_file():
            raise FileNotFoundError(f"Missing Final2 {family} S4 checkpoint: {path}")
        meta = json.loads((path / "metadata.json").read_text(encoding="utf8"))
        source.unified_g2.validate_checkpoint(meta, ex, FAMILIES[family],
                                               source.FEATURE_NAMES, path)
        if meta.get("model_names") != FAMILIES[family]:
            raise ValueError(f"{family} model list/order mismatch")
        if not np.allclose(meta.get("model_prior"), [.25] * 4):
            raise ValueError(f"{family} classifier does not use uniform 4-model prior")

    environment(a.seed)
    estimators = {family: keras.saving.load_model(path / "best.keras")
                  for family, path in classifier_dirs.items()}
    # Same generator, RNG initialization and batch strategy as the
    # original Final2 cross_race_add_vs_ddm4.py.
    sim, counters = ex.simulator(bf, GENERATOR, a.seed + 800000, model_only=False)

    rows = []
    for start in range(0, a.n, a.batch_size):
        raw = sim.sample(min(a.batch_size, a.n - start))
        gamma = np.asarray(raw["gamma"], dtype=float).reshape(-1)
        lo, hi = PRIORS["gamma"]
        if np.any((gamma < lo) | (gamma > hi)):
            raise RuntimeError("Generated gamma outside Final2 prior")
        conditions = {k: raw[k] for k in ("trials", "summary_mask", "n_trials")}
        predictions = {
            family: classify(estimators[family], conditions, FAMILIES[family])
            for family in FAMILIES
        }
        for j in range(len(gamma)):
            record = {
                "sim_id": start + j, "generator": GENERATOR,
                "true_d": float(np.asarray(raw["d"])[j].reshape(-1)[0]),
                "true_a": float(np.asarray(raw["a"])[j].reshape(-1)[0]),
                "true_gamma": float(gamma[j]),
                "n_retained_trials": int(np.asarray(raw["summary_mask"][j]).sum()),
            }
            for family, (prob, bf_value) in predictions.items():
                record[f"{family}_logBF_Mul_Add"] = float(bf_value[j])
                record[f"{family}_best_model"] = FAMILIES[family][int(prob[j].argmax())]
                record.update({f"{family}_p_{label}": float(prob[j, ix])
                               for ix, label in enumerate(LABELS)})
            record["DDM_minus_RACE_logBF_Mul_Add"] = (
                record["DDM_logBF_Mul_Add"] - record["RACE_logBF_Mul_Add"]
            )
            rows.append(record)
        print(f"[DUAL CROSS] {min(start + a.batch_size, a.n)}/{a.n}", flush=True)
    frame = pd.DataFrame(rows)
    verification = {"status": "not_requested", "source": str(old_file)}
    if old_file.is_file() and a.verify_existing_ddm != "off":
        original = pd.read_csv(old_file)
        if len(original) != len(frame):
            raise RuntimeError(f"Existing DDM count {len(original)} != regenerated {len(frame)}")
        exact_cols = ["sim_id", "n_retained_trials", "DDM_best_model"]
        numeric_cols = ["true_d", "true_a", "true_gamma", "DDM_logBF_Mul_Add",
                        *[f"DDM_p_{x}" for x in LABELS]]
        for col in exact_cols:
            if not original[col].equals(frame[col]):
                raise RuntimeError(f"Existing DDM simulation differs at column {col}")
        for col in numeric_cols:
            if not np.allclose(original[col], frame[col], rtol=1e-5, atol=1e-5):
                maximum = float(np.max(np.abs(original[col].to_numpy() - frame[col].to_numpy())))
                raise RuntimeError(
                    f"Existing DDM simulation differs at {col}: max abs error {maximum}. "
                    "Do not combine unmatched runs as paired data."
                )
        verification["status"] = "matched_existing_DDM_simulations_and_predictions"
    elif not old_file.is_file():
        verification["status"] = "no_existing_DDM_to_compare"

    summary = {
        "experiment": f"{a.dataset}_final2_race_add_to_ddm4_race4",
        "profile": PROFILE,
        "generator": GENERATOR,
        "generator_prior": {key: list(PRIORS[key]) for key in ("d", "a", "gamma")},
        "classifier_training_priors": {key: list(val) for key, val in PRIORS.items()},
        "classifier_model_prior": [0.25] * 4,
        "classifiers": {family: {
            "models": models,
            "checkpoint": str(classifier_dirs[family] / "best.keras")
        } for family, models in FAMILIES.items()},
        "n": len(frame),
        "seed": a.seed,
        "batch_size": a.batch_size,
        "input_sha256": ex.sha256,
        "source_value_max": ex.value_max,
        "simulation_stats": counters,
        "ddm_reproduction_check": verification,
    }
    for family, models in FAMILIES.items():
        values = frame[f"{family}_logBF_Mul_Add"].to_numpy()
        counts = frame[f"{family}_best_model"].value_counts()
        summary[family] = {
            "Mul_wins_over_Add": int((values > 0).sum()),
            "Add_wins_over_Mul": int((values < 0).sum()),
            "mean_logBF_Mul_Add": float(values.mean()),
            "median_logBF_Mul_Add": float(np.median(values)),
            "winner_counts": {m: int(counts.get(m, 0)) for m in models},
            "mean_probabilities": {
                m: float(frame[f"{family}_p_{label}"].mean())
                for m, label in zip(models, LABELS)
            },
        }
    dif = frame["DDM_minus_RACE_logBF_Mul_Add"].to_numpy()
    summary["DDM_minus_RACE"] = {
        "mean_logBF_Mul_Add_difference": float(dif.mean()),
        "median_logBF_Mul_Add_difference": float(np.median(dif)),
        "DDM_more_Mul_favoring_n": int((dif > 0).sum()),
    }
    dest.mkdir(parents=True, exist_ok=False)
    frame.to_csv(dest / "per_simulation.csv", index=False)
    dump(dest / "summary.json", summary)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(frame["DDM_logBF_Mul_Add"], bins=40, alpha=.6, label="DDM4")
    ax.hist(frame["RACE_logBF_Mul_Add"], bins=40, alpha=.6, label="RACE4")
    ax.axvline(0, color="gray", ls="--")
    ax.legend()
    ax.set(xlabel="log BF (Mul / Add)", ylabel="Simulated participants")
    fig.tight_layout()
    fig.savefig(dest / "both_logBF_mul_add.png", dpi=160)
    plt.close(fig)
    print("[DUAL CROSS RESULT]", json.dumps(summary, indent=2), flush=True)
    print("[OUTPUT]", dest, flush=True)


if __name__ == "__main__":
    evaluate()
