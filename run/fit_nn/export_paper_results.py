#!/usr/bin/env python3
"""Read-only Final2 publication exporter (NumPy, pandas, matplotlib; no GPU).

Run from the repository root:
    python run/fit_nn/export_paper_results.py
Or invoke the script by absolute path from any directory.
The default input is <repo>/outputs, and the default output is
<repo>/outputs/paper_results/final2. Existing generated files are refreshed
only after all required inputs have been validated and all outputs built.
Figures are exported only as 300-DPI PNGs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.titlesize": 11, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 9, "axes.linewidth": 0.8})
import numpy as np
import pandas as pd

DATASETS = {"food_equal": "Present study", "krajbich2010": "Krajbich et al. (2010)",
            "tavares2017": "Tavares et al. (2017)"}
EXPECTED_N = {"food_equal": 40, "krajbich2010": 39, "tavares2017": 25}
DDM = ["aDDM_1", "aDDM_2", "aDDM_t", "aDDM_g"]
RACE = ["aRACE_1", "aRACE_2", "aRACE_t", "aRACE_g"]
FAMILIES = {"DDM4": DDM, "RACE4": RACE, "ALL8": DDM + RACE}
LABELS = ["NoAtt", "AttOnly", "Mul", "Add"]
PRIORS = {"d": [0.1, 5.0], "a": [0.5, 10.0], "theta": [0.0, 1.0],
          "gamma": [0.0, 2.0]}
COLORS = {"DDM4": "#3274A1", "RACE4": "#C44E52"}
DISPLAY_FAMILY = {"DDM4": "DDMs", "RACE4": "RACE models", "ALL8": "All models"}
SEED = 20261102
BOOT_SEED = 20261221


def require(condition, msg):
    if not condition:
        raise ValueError(str(msg))


def read_csv(path, columns=(), **kwargs):
    df = pd.read_csv(path, **kwargs)
    require(not df.empty, f"{path}: empty CSV")
    require(set(columns) <= set(df.columns), f"{path}: missing {set(columns)-set(df.columns)}")
    return df


def read_json(path):
    with path.open() as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def classifier_dir(root, family):
    return root / "classifier" / ("" if family == "ALL8" else "__".join(FAMILIES[family])) / "formal"


def check_probabilities(df, models, winner, path):
    p = df[models].to_numpy(float)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1 + 1e-7).all(),
            f"{path}: invalid probabilities")
    require(np.allclose(p.sum(1), 1, atol=1e-5), f"{path}: probabilities do not sum to 1")
    win = df[winner].astype(str).to_numpy()
    require(set(win) <= set(models), f"{path}: unexpected winner")
    chosen = p[np.arange(len(p)), [models.index(x) for x in win]]
    require(np.allclose(chosen, p.max(1), atol=1e-7, rtol=1e-7),
            f"{path}: winner is not probability argmax")


def check_meta(folder, slug, family):
    models = FAMILIES[family]
    m = read_json(folder / "metadata.json")
    mf = read_json(folder / "final2_manifest.json")
    config = mf["unified_config"]
    norm = mf["normalization_and_data"]
    require(mf["dataset"] == slug and mf["experiment"] == slug + "_final2" and mf["stage"] == "s4",
            f"{folder}: wrong dataset/stage")
    require(config["profile"] == "unified_final2_v1" and config["priors"] == PRIORS,
            f"{folder}: non-Final2 priors")
    require(config["models"] == DDM + RACE and config["shared_fixed_parameters"] == {"ndt": 0, "s": 1, "lam": -1},
            f"{folder}: unexpected model contract")
    require(config["value_normalization"]["method"] == "dataset_max" and norm["normalized_value_max"] == 1,
            f"{folder}: unexpected normalization")
    require(mf["selected_models"] == models and m["model_names"] == models,
            f"{folder}: models do not match candidate set")
    require(m["input_sha256"] == norm["input_sha256"] and m["max_trials"] == norm["max_trials"],
            f"{folder}: inconsistent data metadata")
    ps = m["prior_spec"]
    require(ps["profile"] == "unified_final2_v1", f"{folder}: wrong metadata prior profile")
    for model in models:
        expected = {k: PRIORS[k] for k in ["d", "a"]}
        if model.endswith("_t"):
            expected["theta"] = PRIORS["theta"]
        if model.endswith("_g"):
            expected["gamma"] = PRIORS["gamma"]
        require(ps["free_priors"][model] == expected, f"{folder}: per-model prior mismatch: {model}")
    require(np.allclose(m["model_prior"], 1 / len(models)), f"{folder}: nonuniform training prior")
    rp = read_json(folder / "real_data" / "model_prior.json")
    require(rp["model_names"] == models and all(np.allclose(rp[k], 1 / len(models))
            for k in ["training_prior", "inference_prior"]), f"{folder}: inference prior mismatch")
    require(len(m["features"]) == 17, f"{folder}: wrong feature count")
    return m, mf


def read_real(folder, models):
    path = folder / "real_data" / "model_probabilities.csv"
    df = read_csv(path, ["subj", "best_model", *models], dtype={"subj": str}).set_index("subj")
    require(df.index.is_unique, f"{path}: duplicate subjects")
    check_probabilities(df, models, "best_model", path)
    means = read_csv(folder / "real_data" / "mean_model_probabilities.csv",
                     ["model", "mean_probability", "n_subjects"]).set_index("model")
    require(set(means.index) == set(models) and np.allclose(means.loc[models, "mean_probability"],
            df[models].mean().values, atol=1e-7) and means.n_subjects.eq(len(df)).all(),
            f"{folder}: mean probability CSV disagrees with subject probabilities")
    if len(models) == 4:
        bf = read_csv(folder / "real_data" / "pairwise_log_bayes_factors.csv",
                      ["subj", "numerator", "denominator", "log_bayes_factor"], dtype={"subj": str})
        bf = bf[(bf.numerator == models[2]) & (bf.denominator == models[3])].set_index("subj")
        require(bf.index.is_unique and set(bf.index) == set(df.index), f"{folder}: missing Mul/Add log BF")
        df["logBF"] = bf.loc[df.index, "log_bayes_factor"].astype(float)
        require(np.isfinite(df.logBF).all(), f"{folder}: nonfinite log BF")
        positive = (df[models[2]] > 0) & (df[models[3]] > 0)
        require(np.allclose(df.logBF[positive], np.log(df.loc[positive, models[2]]) -
                            np.log(df.loc[positive, models[3]]), atol=1e-5, rtol=1e-5),
                f"{folder}: log BF differs from uniform-prior posterior log odds")
    return df


def read_dual(root, slug, data_hash, cross_seed):
    folder = root / "cross_architecture" / "generated_aRACE_g__tested_DDM4_RACE4" / "formal" / f"seed_{cross_seed}"
    path = folder / "per_simulation.csv"
    summ = read_json(folder / "summary.json")
    expected = ["sim_id", "generator", "true_d", "true_a", "true_gamma", "n_retained_trials",
                "DDM_minus_RACE_logBF_Mul_Add"]
    for prefix in ("DDM", "RACE"):
        expected += [f"{prefix}_best_model", f"{prefix}_logBF_Mul_Add"] + [f"{prefix}_p_{l}" for l in LABELS]
    f = read_csv(path, expected).set_index("sim_id")
    require(f.index.is_unique and len(f) == 1000 and summ["n"] == len(f) and summ["seed"] == cross_seed,
            f"{folder}: expected 1000 paired simulations")
    require(f.generator.eq("aRACE_g").all() and summ["generator"] == "aRACE_g" and
            summ["profile"] == "unified_final2_v1" and summ["input_sha256"] == data_hash and
            summ["classifier_training_priors"] == PRIORS and
            summ["generator_prior"] == {k: PRIORS[k] for k in ["d", "a", "gamma"]} and
            np.allclose(summ["classifier_model_prior"], 0.25), f"{folder}: cross provenance mismatch")
    for k in ("d", "a", "gamma"):
        require(f["true_" + k].between(*PRIORS[k]).all(), f"{folder}: generator parameter outside prior")
    require(f.n_retained_trials.gt(5).all(), f"{folder}: invalid retained trial count")
    result = {}
    for prefix, models in (("DDM", DDM), ("RACE", RACE)):
        require(summ["classifiers"][prefix]["models"] == models, f"{folder}: cross candidate mismatch")
        cols = [f"{prefix}_p_{l}" for l in LABELS]
        df = f[cols + [f"{prefix}_best_model", f"{prefix}_logBF_Mul_Add"]].copy()
        df.columns = [*models, "best_model", "logBF"]
        check_probabilities(df, models, "best_model", path)
        require(np.isfinite(df.logBF).all(), f"{folder}: nonfinite log BF")
        good = (df[models[2]] > 0) & (df[models[3]] > 0)
        require(np.allclose(df.logBF[good], np.log(df.loc[good, models[2]]) -
                            np.log(df.loc[good, models[3]]), atol=1e-5, rtol=1e-5),
                f"{folder}: cross log BF mismatch")
        require(np.allclose(df.logBF.mean(), summ[prefix]["mean_logBF_Mul_Add"], atol=1e-7),
                f"{folder}: cross summary mismatch")
        result[prefix + "4"] = df
    delta = result["DDM4"].logBF - result["RACE4"].logBF
    require(np.allclose(delta, f.DDM_minus_RACE_logBF_Mul_Add, atol=1e-7),
            f"{folder}: unpaired/inconsistent log BF")
    return result, f


def model_summary(df, models, slug, family):
    p, n = df[models], len(df)
    best = df.best_model.value_counts()
    rows = []
    ranks = p.mean().rank(ascending=False, method="min")
    for model in models:
        cols = p[model]
        rows.append(dict(dataset=slug, family=family, model=model, n=n,
                         best_count=int(best.get(model, 0)), best_pct=100 * best.get(model, 0) / n,
                         mean_probability=cols.mean(), sd_probability=cols.std(ddof=1),
                         se_probability=cols.sem(), mean_probability_rank=int(ranks[model])))
    return rows


def contrasts(df, models):
    mul, add = models[2:4]
    return pd.DataFrame({"best_pp": 100. * (df.best_model.eq(mul).astype(int) - df.best_model.eq(add).astype(int)),
                         "posterior_pp": 100. * (df[mul] - df[add]),
                         "mul_gt_add_pct": 100. * df[mul].gt(df[add]).astype(int),
                         "logBF": df.logBF}, index=df.index)


def comparison_summary(df, models, slug, family):
    row = dict(dataset=slug, family=family, n=len(df))
    c = contrasts(df, models)
    for i, label in enumerate(LABELS):
        p = df[models[i]]
        count = int(df.best_model.eq(models[i]).sum())
        row.update({f"best_count_{label}": count, f"best_pct_{label}": 100 * count / len(df),
                    f"mean_p_{label}": p.mean(), f"sd_p_{label}": p.std(ddof=1),
                    f"se_p_{label}": p.sem()})
    row.update(mul_minus_add_best_pct=c.best_pp.mean(), mul_minus_add_mean_p_pp=c.posterior_pp.mean(),
               n_mul_gt_add=int((c.mul_gt_add_pct > 0).sum()), pct_mul_gt_add=c.mul_gt_add_pct.mean(),
               mean_logBF_mul_add=c.logBF.mean(), median_logBF_mul_add=c.logBF.median(),
               sd_logBF_mul_add=c.logBF.std(ddof=1))
    return row


def paired_effect(ddm, race, slug, rng, n_boot):
    require(set(ddm.index) == set(race.index), f"{slug}: paired IDs differ")
    race = race.loc[ddm.index]
    c = contrasts(ddm, DDM) - contrasts(race, RACE)
    row = dict(dataset=slug, n=len(c))
    # Resample the paired participants, not the two classifier outputs independently.
    # Batching limits memory for large simulations.
    boot = np.concatenate([c.to_numpy()[rng.integers(len(c), size=(min(256, n_boot-i), len(c)))].mean(1)
                           for i in range(0, n_boot, 256)], axis=0)
    for j, k in enumerate(c.columns):
        x = c[k]
        low, high = np.quantile(boot[:, j], [.025, .975])
        row.update({f"ddm_minus_race_{k}": x.mean(), f"{k}_sd": x.std(ddof=1),
                    f"{k}_median": x.median(), f"{k}_ci_low": low, f"{k}_ci_high": high,
                    f"{k}_n_positive": int(x.gt(0).sum()), f"{k}_pct_positive": 100 * x.gt(0).mean()})
    return row, c


def grouped_all8(df, slug):
    groups = {"architecture": {"DDM": DDM, "RACE": RACE},
              "attention": {label: [DDM[i], RACE[i]] for i, label in enumerate(LABELS)}}
    rows = []
    for kind, items in groups.items():
        for group, models in items.items():
            values = df[models].sum(axis=1)
            best = int(df.best_model.isin(models).sum())
            rows.append(dict(dataset=slug, grouping=kind, group=group, n=len(df), best_count=best,
                             best_pct=100 * best / len(df), mean_probability=values.mean(),
                             sd_probability=values.std(ddof=1), se_probability=values.sem()))
    return rows


def read_recovery(folder, models, slug, family):
    d = folder / "diagnostics"
    counts = read_csv(d / "confusion_counts.csv", models, index_col=0).loc[models, models]
    require((counts.values >= 0).all() and np.allclose(counts.sum(1), 2000),
            f"{folder}: incomplete held-out recovery (expected 2000 per model)")
    p = read_csv(d / "predictions.csv", ["true_model", "pred_model", *models])
    check_probabilities(p, models, "pred_model", d / "predictions.csv")
    tab = pd.crosstab(p.true_model, p.pred_model).reindex(index=models, columns=models, fill_value=0)
    require(np.array_equal(tab.values, counts.values), f"{folder}: prediction/confusion mismatch")
    m = read_json(d / "metrics.json")
    acc = np.trace(counts.values) / counts.values.sum()
    require(np.isclose(acc, m["accuracy"]), f"{folder}: recovery accuracy mismatch")
    reliability = read_csv(d / "reliability.csv", ["lower", "upper", "n", "confidence", "accuracy"])
    require(reliability.n.sum() == len(p), f"{folder}: incomplete calibration")
    expected_ece = (reliability.n * (reliability.confidence - reliability.accuracy).abs()).sum() / len(p)
    require(np.isclose(expected_ece, m["ece"], atol=1e-6), f"{folder}: ECE mismatch")
    rows = []
    for model in models:
        rows.append(dict(dataset=slug, family=family, model=model, n_generated=2000,
                         n_correct=int(counts.loc[model, model]), recall=counts.loc[model, model] / 2000,
                         mean_true_probability=p.loc[p.true_model.eq(model), model].mean()))
    summary = dict(dataset=slug, family=family, n_test=len(p), accuracy=acc,
                   family_accuracy=m["family_accuracy"] if family == "ALL8" else np.nan,
                   log_loss=m["log_loss"], brier=m["brier"], ece=m["ece"])
    return summary, rows, counts, reliability


def draw_finish(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel_label(ax, label):
    ax.text(-.14, 1.06, label, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")


def advantage_plot(rows, folder, name):
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 5.8), layout="constrained", sharex=True)
    x = np.arange(len(DATASETS))
    for ax, k, label, letter in zip(axes,
            ["mul_minus_add_best_pct", "mul_minus_add_mean_p_pp"],
            ["Best-model share", "Mean posterior probability"], "AB"):
        for i, fam in enumerate(["DDM4", "RACE4"]):
            ds = df[df.family.eq(fam)].set_index("dataset").loc[list(DATASETS)]
            offset = -.19 if i == 0 else .19
            bars = ax.bar(x + offset, ds[k], width=.34, color=COLORS[fam], label=DISPLAY_FAMILY[fam])
            ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=8)
        ax.axhline(0, color="#444", linewidth=.8)
        ax.set_xticks(x, list(DATASETS.values()))
        ax.set_ylim(-112, 112 if df[k].max() > 20 else 15)
        ax.set_title(label, loc="left")
        ax.set_ylabel("Mul − Add (%)")
        panel_label(ax, letter)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    draw_finish(fig, folder, name)


def all8_plot(rows, folder):
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.5), layout="constrained", sharey="row")
    for j, (slug, name) in enumerate(DATASETS.items()):
        sub = df[df.dataset.eq(slug)].set_index("model").loc[DDM + RACE]
        for i, k in enumerate(["best_pct", "mean_probability"]):
            ax = axes[i, j]
            vals = sub[k] * (100 if i else 1)
            bars = ax.bar(range(8), vals, color=[COLORS["DDM4"]]*4+[COLORS["RACE4"]]*4, width=.75)
            ax.bar_label(bars, labels=[f"{v:.1f}" if v >= 1 else "" for v in vals],
                         padding=2, fontsize=8)
            ax.set_xticks(range(8), ["D-"+l for l in LABELS]+["R-"+l for l in LABELS],
                          rotation=55, ha="right", fontsize=8)
            ax.set_ylim(0, 112)
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(["Best-model share (%)", "Mean posterior probability (%)"][i])
                panel_label(ax, "AB"[i])
            ax.spines[["top","right"]].set_visible(False)
    draw_finish(fig, folder, "fig4_all8_comparison")


def recovery_plot(matrices, folder):
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), layout="constrained")
    for i, (fam, models) in enumerate(FAMILIES.items()):
        for j, (slug, name) in enumerate(DATASETS.items()):
            ax = axes[i,j]
            c = matrices[slug,fam]
            vals = c.div(c.sum(1), axis=0).values
            im = ax.imshow(vals, vmin=0, vmax=1, cmap="Blues")
            labs = LABELS if len(models)==4 else ["D-"+l for l in LABELS]+["R-"+l for l in LABELS]
            ax.set_xticks(range(len(models)), labs, rotation=50, ha="right", fontsize=7)
            ax.set_yticks(range(len(models)), labs, fontsize=7)
            if i == 0:
                ax.set_title(name, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{DISPLAY_FAMILY[fam]}\nGenerating model")
            if i == 2:
                ax.set_xlabel("Predicted model")
            for a in range(len(models)):
                for b in range(len(models)):
                    ax.text(b,a,f"{vals[a,b]:.2f}",ha="center",va="center",
                            fontsize=6 if len(models)==8 else 8,color="white" if vals[a,b]>.6 else "#222")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.6, label="Recovery probability")
    draw_finish(fig, folder, "supp_model_recovery")


def calibration_plot(rels, recovery, folder):
    fig, axes = plt.subplots(3,3,figsize=(10.5,9.5),layout="constrained",sharex=True,sharey=True)
    scores = pd.DataFrame(recovery).set_index(["dataset","family"])
    for i,fam in enumerate(FAMILIES):
        for j,(slug,name) in enumerate(DATASETS.items()):
            ax = axes[i,j]
            d = rels[slug,fam]
            ax.plot([0,1],[0,1],"--",color="#777",lw=.8)
            ax.plot(d.confidence,d.accuracy,"o-",color="#3274A1",ms=3)
            ax.set(xlim=(0,1.02),ylim=(0,1.02))
            if i == 0: ax.set_title(name)
            ax.text(.04,.9,f"ECE = {scores.loc[(slug,fam),'ece']:.3f}",transform=ax.transAxes,fontsize=8)
            if j == 0: ax.set_ylabel(f"{DISPLAY_FAMILY[fam]}\nObserved accuracy")
            if i == 2: ax.set_xlabel("Mean confidence")
    draw_finish(fig, folder, "supp_model_calibration")


def paired_plot(deltas, folder):
    fig, axes = plt.subplots(1,3,figsize=(11,3.6),layout="constrained",sharey=False)
    for ax,(slug,name) in zip(axes,DATASETS.items()):
        x = deltas[slug].logBF
        ax.hist(x,bins=40,color="#3274A1",edgecolor="white",linewidth=.25)
        ax.axvline(0,color="#333",ls="--")
        ax.axvline(x.mean(),color="#C44E52")
        ax.set_title(name)
        ax.set_xlabel("Δ log BF (DDM − RACE)")
        ax.text(.04,.96,f"Δ > 0: {100*x.gt(0).mean():.1f}%",transform=ax.transAxes,va="top",fontsize=9)
    axes[0].set_ylabel("Simulated participants")
    draw_finish(fig, folder, "supp_paired_logBF")


def gamma_plot(rows, folder):
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(2,3,figsize=(11,6.4),layout="constrained",sharey="row")
    for j,(slug,name) in enumerate(DATASETS.items()):
        for i,k in enumerate(["pct_mul_gt_add","mean_logBF_mul_add"]):
            ax = axes[i,j]
            for fam in ["DDM4","RACE4"]:
                d = df[(df.dataset==slug)&(df.family==fam)]
                ax.plot(d.gamma_bin, d[k], "o-", color=COLORS[fam], label=DISPLAY_FAMILY[fam])
            ax.axhline(0,color="#777",lw=.7)
            if not i: ax.set_title(name)
            if j==0: ax.set_ylabel(["Mul > Add (%)", "Mean log BF (Mul/Add)"][i])
            ax.tick_params(axis="x",rotation=30)
            if i==1: ax.set_xlabel(r"Generating $\gamma$")
    axes[0,0].legend(frameon=False)
    draw_finish(fig,folder,"supp_gamma_analysis")


def fmt(x):
    if pd.isna(x): return "—"
    if isinstance(x, (float, np.floating)): return f"{x:.4f}"
    return str(x)


def markdown_table(df, columns=None):
    if columns: df = df[columns]
    lines = ["| " + " | ".join(df.columns) + " |", "| " + " | ".join(["---"]*len(df.columns)) + " |"]
    lines += ["| " + " | ".join(fmt(x).replace("|","\\|") for x in row) + " |"
              for row in df.itertuples(index=False,name=None)]
    return "\n".join(lines)


def report(tables, verification, folder, n_boot):
    out = ["# Final2 paper results", "", "All numbers computed from existing S5/S6 and paired RACE-Add simulations; no retraining.",
           "Probability columns are fractions unless explicitly suffixed pct or pp. Best-model shares and pairwise Mul > Add are distinct.",
           "Within-set log BF = log posterior odds under uniform model priors. Positive DDM − RACE contrasts indicate greater relative Mul support in DDM4.",
           f"Paired percentile bootstrap: {n_boot} resamples (seed {BOOT_SEED}); intervals quantify participant/simulation sampling, not uncertainty from training or dataset selection.",
           "ALL8 architecture/group probabilities sum mutually exclusive model probabilities; no pooling of four-model probabilities.",
           ""]
    for key,title,cols in [
        ("dataset_summary","Dataset audit",["dataset","input_subjects","retained_subjects","input_trials","retained_trials","excluded_trials","mean_retained_trials","sd_retained_trials","min_retained_trials","max_retained_trials","raw_value_min","raw_value_max"]),
        ("simulation_comparison","Simulation study",None),
        ("simulation_architecture_effect","Simulation paired architecture effect",None),
        ("empirical_comparison","Empirical model comparison",None),
        ("empirical_architecture_effect","Empirical paired architecture effect",None),
        ("all8_model_comparison","Eight-model comparison",None),
        ("all8_grouped_comparison","Eight-model grouped probabilities",None),
        ("model_recovery_summary","Recovery and calibration",None),
        ("model_recovery_per_model","Per-model recovery",None),
        ("simulation_gamma_analysis","Generating gamma sensitivity (descriptive)",None),
        ("checkpoint_training_summary","Training settings and selected epochs",None)]:
        df = tables[key]
        # Keep the report legible; full fields remain in CSV.
        if key.endswith("_comparison") and key in ["simulation_comparison","empirical_comparison"]:
            cols=["dataset","family","n","best_count_Mul","best_count_Add","mean_p_Mul","mean_p_Add",
                  "mul_minus_add_best_pct","mul_minus_add_mean_p_pp","pct_mul_gt_add","mean_logBF_mul_add"]
        elif key.endswith("_architecture_effect"):
            cols=["dataset","n","ddm_minus_race_best_pp","ddm_minus_race_posterior_pp","ddm_minus_race_mul_gt_add_pct",
                  "ddm_minus_race_logBF","logBF_ci_low","logBF_ci_high","logBF_pct_positive"]
        elif key=="simulation_gamma_analysis":
            cols=["dataset","family","gamma_bin","n","pct_mul_gt_add","mean_logBF_mul_add",
                  "mul_minus_add_best_pct","mul_minus_add_mean_p_pp"]
        out += ["## "+title,"",markdown_table(df,cols),"",f"Full table: tables/{key}.csv",""]
    out += ["## Verification","",*["- "+v for v in verification],""]
    (folder/"paper_results.md").write_text("\n".join(out),encoding="utf-8")


def build(args, stage):
    tabs = {k: [] for k in ["dataset_summary","simulation_comparison","simulation_architecture_effect",
            "empirical_comparison","empirical_architecture_effect","all8_model_comparison","all8_grouped_comparison",
            "model_recovery_summary","model_recovery_per_model","simulation_gamma_analysis","checkpoint_training_summary",
            "model_recovery_confusion_counts","model_calibration_bins"]}
    matrices, reliabilities, deltas, verification = {}, {}, {}, []
    rng = np.random.default_rng(BOOT_SEED)
    config_hashes = set()
    for slug in DATASETS:
        root = args.outputs_root / (slug+"_final2")
        print(f"Reading {root}", flush=True)
        real, metas, manifests, audits = {}, {}, {}, {}
        for fam,models in FAMILIES.items():
            d = classifier_dir(root,fam)
            m,mf = check_meta(d,slug,fam)
            metas[fam],manifests[fam] = m,mf
            real[fam] = read_real(d,models)
            require(len(real[fam]) == EXPECTED_N[slug],f"{d}: unexpected empirical n")
            audit = read_csv(d/"real_data"/"trial_audit.csv",["subj","input_trials","retained_trials","included"],dtype={"subj":str}).set_index("subj")
            include = audit.included.astype(str).str.lower().eq("true")
            require(audit.index.is_unique and set(audit.index[include]) == set(real[fam].index)
                    and audit.retained_trials.le(audit.input_trials).all()
                    and audit.retained_trials.ge(0).all() and audit.input_trials.ge(0).all()
                    and audit.retained_trials[include].gt(5).all(), f"{d}: invalid trial audit")
            audits[fam]=audit[["input_trials","retained_trials","included"]].sort_index()
            s,rows,counts,rel = read_recovery(d,models,slug,fam)
            tabs["model_recovery_summary"].append(s)
            tabs["model_recovery_per_model"].extend(rows)
            matrices[slug,fam],reliabilities[slug,fam]=counts,rel
            for true in models:
                for pred in models:
                    tabs["model_recovery_confusion_counts"].append(dict(dataset=slug,family=fam,
                        true_model=true,predicted_model=pred,count=int(counts.loc[true,pred]),
                        proportion=counts.loc[true,pred]/counts.loc[true].sum()))
            tabs["model_calibration_bins"].extend(rel.assign(dataset=slug,family=fam).to_dict("records"))
            best=read_json(d/"best.json")
            hist=read_csv(d/"history.csv",["epoch","val_loss"])
            require(hist.epoch.eq(best["epoch"]-1).any(),f"{d}: best checkpoint epoch absent from history")
            require(np.isclose(hist.loc[hist.epoch.eq(best["epoch"]-1),"val_loss"].iloc[0],best["val_loss"],rtol=1e-5),
                    f"{d}: best checkpoint loss differs from history")
            tabs["checkpoint_training_summary"].append(dict(dataset=slug,family=fam,bayesflow=m["bayesflow"],
                seed=m["seed"],max_trials=m["max_trials"],max_epochs=m["config"]["epochs"],
                batches_per_epoch=m["config"]["num_batches_per_epoch"],batch_size=m["config"]["batch_size"],
                completed_epochs=len(hist),best_epoch_one_based=best["epoch"],best_val_loss=best["val_loss"],
                lr_patience=m["reduce_lr_patience"],early_stop_patience=m["early_stopping_patience"]))
        hashes={m["input_sha256"] for m in metas.values()}
        require(len(hashes)==1 and len({m["max_trials"] for m in metas.values()})==1,
                f"{root}: checkpoint designs differ")
        data_hash=next(iter(hashes))
        config_hashes.update(m["normalization_and_data"]["config_sha256"] for m in manifests.values())
        require(all(set(x.index)==set(real["ALL8"].index) for x in real.values()), f"{root}: subject IDs differ")
        a=audits["ALL8"]
        require(all(a.equals(x) for x in audits.values()),f"{root}: audit disagrees across candidate sets")
        mf=manifests["ALL8"]
        input_path=Path(mf["input"])
        # If the old absolute path is unavailable, also check the repository-relative data file.
        candidates=[input_path,args.outputs_root.parent/"data"/slug/input_path.name]
        # Avoid assuming a nonstandard input belongs to the default data directory.
        if input_path.parent.name != slug: candidates=[input_path]
        live=next((p for p in candidates if p.is_file()),None)
        if live:
            require(sha256(live)==data_hash,f"{live}: live file SHA differs from checkpoint")
            verification.append(f"{slug}: live input SHA256 matched {data_hash}.")
        else:
            verification.append(f"{slug}: input CSV not available locally; matching recorded SHA256 across checkpoints and simulation ({data_hash}); live bytes not checked.")
        ren=a.loc[real["ALL8"].index,"retained_trials"]
        norm=mf["normalization_and_data"]
        tabs["dataset_summary"].append(dict(dataset=slug,input_subjects=len(a),retained_subjects=len(ren),
            input_trials=int(a.input_trials.sum()),retained_trials=int(ren.sum()),excluded_trials=int(a.input_trials.sum()-ren.sum()),
            mean_retained_trials=ren.mean(),sd_retained_trials=ren.std(ddof=1),min_retained_trials=ren.min(),
            max_retained_trials=ren.max(),raw_value_min=norm["raw_value_min"],raw_value_max=norm["raw_value_max"],
            source_input=str(input_path),input_sha256=data_hash,config_sha256=norm["config_sha256"],
            model_priors=json.dumps(PRIORS),max_trials=norm["max_trials"]))
        gen,raw=read_dual(root,slug,data_hash,args.cross_seed)
        for fam in ["DDM4","RACE4"]:
            models=FAMILIES[fam]
            tabs["simulation_comparison"].append(comparison_summary(gen[fam],models,slug,fam))
            tabs["empirical_comparison"].append(comparison_summary(real[fam],models,slug,fam))
            for i,(lo,hi) in enumerate(zip([0,.5,1,1.5],[.5,1,1.5,2])):
                mask=raw.true_gamma.ge(lo)&(raw.true_gamma.le(hi) if i==3 else raw.true_gamma.lt(hi))
                require(mask.any(),f"{root}: empty gamma bin")
                row=comparison_summary(gen[fam].loc[mask],models,slug,fam)
                row.update(gamma_bin=f"{lo:g}–{hi:g}",gamma_low=lo,gamma_high=hi)
                tabs["simulation_gamma_analysis"].append(row)
        s,c=paired_effect(gen["DDM4"],gen["RACE4"],slug,rng,args.bootstrap)
        tabs["simulation_architecture_effect"].append(s)
        deltas[slug]=c
        s,_=paired_effect(real["DDM4"],real["RACE4"],slug,rng,args.bootstrap)
        tabs["empirical_architecture_effect"].append(s)
        tabs["all8_model_comparison"].extend(model_summary(real["ALL8"],DDM+RACE,slug,"ALL8"))
        tabs["all8_grouped_comparison"].extend(grouped_all8(real["ALL8"],slug))
        verification.append(f"{slug}: 3 matching Final2 checkpoints, {len(ren)} real participants, 1000 paired RACE-Add simulations, 2000 held-out simulations per generating model; audit and classifier results validated.")
        if slug=="tavares2017":
            verification.append(f"Tavares checkpoint uses {input_path}; {int(a.input_trials.sum())} input / {int(ren.sum())} retained trials. Do not assume the alternative canonical off-item-QC dataset was used.")
    require(len(config_hashes)==1,"Final2 config SHA differs across datasets")
    verification.append("All nine classifiers share Final2 parameter configuration and uniform model priors. Each classifier is validated separately; no prior mixing.")
    tables={k:pd.DataFrame(v) for k,v in tabs.items()}
    (stage/"tables").mkdir()
    (stage/"figures").mkdir()
    for key,df in tables.items(): df.to_csv(stage/"tables"/(key+".csv"),index=False)
    fig=stage/"figures"
    advantage_plot(tabs["simulation_comparison"],fig,"fig2_simulation_comparison")
    advantage_plot(tabs["empirical_comparison"],fig,"fig3_empirical_comparison")
    all8_plot(tabs["all8_model_comparison"],fig)
    recovery_plot(matrices,fig)
    calibration_plot(reliabilities,tabs["model_recovery_summary"],fig)
    paired_plot(deltas,fig)
    gamma_plot(tabs["simulation_gamma_analysis"],fig)
    report(tables,verification,stage,args.bootstrap)
    (stage/"verification_report.md").write_text("# Verification report\n\n"+"\n".join("- "+v for v in verification)+"\n",encoding="utf-8")
    (stage/"export_manifest.json").write_text(json.dumps({"version":"final2","cross_seed":args.cross_seed,
        "bootstrap_seed":BOOT_SEED,"bootstrap_resamples":args.bootstrap,"config_sha256":next(iter(config_hashes)),
        "tables":list(tables),"datasets":list(DATASETS)},indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root",type=Path,default=Path(__file__).resolve().parents[2]/"outputs")
    parser.add_argument("--save-root",type=Path,help="defaults to outputs/paper_results/final2")
    parser.add_argument("--cross-seed",type=int,default=SEED)
    parser.add_argument("--bootstrap",type=int,default=5000)
    args=parser.parse_args()
    require(args.bootstrap>=100,"bootstrap must be at least 100")
    args.outputs_root=args.outputs_root.resolve()
    out=(args.save_root or args.outputs_root/"paper_results"/"final2").resolve()
    for slug in DATASETS:
        source=(args.outputs_root/(slug+"_final2")).resolve()
        require(out!=source and source not in out.parents and out not in source.parents,
                "Output may not be inside or contain any input experiment directory.")
    out.parent.mkdir(parents=True,exist_ok=True)
    # A failed validation/plot never publishes a partial report. On success only
    # generated filenames are refreshed; other contents are left untouched.
    with tempfile.TemporaryDirectory(prefix=".final2_paper_",dir=out.parent) as tmp:
        stage=Path(tmp)
        build(args,stage)
        members = sorted(p for p in stage.rglob("*") if p.is_file())
        with zipfile.ZipFile(stage/"paper_results_final2.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for p in members:
                archive.write(p, p.relative_to(stage))
        out.mkdir(exist_ok=True)
        # Remove only the seven obsolete PDFs produced by an earlier version of
        # this exporter, and only from a previously verified Final2 export folder.
        old_manifest = out / "export_manifest.json"
        if old_manifest.is_file() and read_json(old_manifest).get("version") == "final2":
            for png in (stage / "figures").glob("*.png"):
                obsolete = out / "figures" / png.with_suffix(".pdf").name
                if obsolete.is_file():
                    obsolete.unlink()
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                dest=out/p.relative_to(stage)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(str(p),str(dest))
    print(f"Complete: {out}\nRead {out/'paper_results.md'}\nDownload {out/'paper_results_final2.zip'}",flush=True)


if __name__=="__main__":
    main()
