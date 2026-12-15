"""Score the VAE finalists from sweep_vae.py on the held-out test set (GSE81538, 405 tumors).

    make held_out_test_vae
    uv run python breast_cancer_mlp/modeling/held_out_test_vae.py --n-boot 2000

This is the only VAE script that touches the test split (plan: Procedure, step 4). Run it
once, after every choice has been made on validation. By default (`--overwrite`) it warns and
replaces any existing test CSVs so a fresh clone can re-run cleanly; pass `--no-overwrite` to
refuse replacing an earlier run.

Finalists (plan: Procedure, step 3): for each arm (A, B, Blinear) and input, the setting
(latent size, beta) with the best mean validation ROC-AUC over the five biomarkers, averaged
across seeds, from reports/vae_sweep_results.csv. That is 18 finalists, each scored at every
seed it was swept with. Arm Blinear (arm B with linear heads) was added after the first test
run (plan: Deviations); the script was rerun with --overwrite to add it. Arms A and B load
their saved models, so their test results are unchanged by the rerun. Arm C (PCA control) is scored at the latent size of each finalist; it is
deterministic, so it has one run.

A finalist's model is loaded from models/vae/<run_name>/ if present, otherwise retrained with
the same settings and seed and saved there (latent_analysis_vae.py reuses these models). On
a GPU a retrained model can differ slightly from the swept one.

Confidence intervals: the paired percentile bootstrap from compare_test_all_models.py (2,000
resamples of the 405 test tumors, every model scored on the same draws), so VAE and MTL
intervals are computed the same way. Paired differences (plan: Metrics, evidence rule; a
difference counts only when its 95% CI excludes 0):
    - ablation:        arm B - arm A, and arm Blinear - arm A, per input
    - heads:           arm Blinear - arm B (linear vs MLP heads), per input
    - VAE vs PCA:      each arm - PCA control, same input and latent size
    - VAE vs MTL MLP:  each arm - the MTL MLP finalist (wilcoxon1000, the MTL input chosen on
                       validation), and - the MTL MLP on the same input where one was tested
The MTL predictions come from held_out_test_mtl.py; the MTL is not rerun.

Outputs:
    reports/vae_test_results.csv       one row per model, seed and target (test metrics)
    reports/vae_test_summary.csv       per model and target, mean and sd across seeds
    reports/vae_test_predictions.csv   per-tumor test probabilities
    reports/vae_test_metrics.csv       model x target x metric: estimate, 95% bootstrap CI
    reports/vae_test_differences.csv   paired 95% CI of each planned difference
    reports/figures/vae_test_overview.png   mean test ROC-AUC and balanced accuracy per input
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import typer

from breast_cancer_mlp.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, load_features
from breast_cancer_mlp.modeling.compare_test_all_models import (
    INK,
    INK_2,
    METRICS,
    N_BOOT,
    SURFACE,
    TARGETS,
    bootstrap,
    check_reproduces,
    ci_table,
    load_mtl,
    load_test_labels,
    per_seed,
    style_axis,
)
from breast_cancer_mlp.modeling.held_out_test_mtl import (
    TEST_PREDICTIONS_PATH as MTL_PREDICTIONS_PATH,
)
from breast_cancer_mlp.modeling.held_out_test_mtl import flatten_probabilities
from breast_cancer_mlp.modeling.sweep_vae import GRID, RESULTS_PATH, SETTING_COLS
from breast_cancer_mlp.modeling.train_mtl import SCORED_TARGETS, evaluate_biomarkers, pick_device
from breast_cancer_mlp.modeling.train_vae import (
    PROBE_TASKS,
    VAE_ARMS,
    VAE_MODELS_DIR,
    VAEConfig,
    load_vae,
    pca_control,
    train,
)
from breast_cancer_mlp.modeling.vae import encode_mu, probe_proba

TEST_RESULTS_PATH = REPORTS_DIR / "vae_test_results.csv"
TEST_SUMMARY_PATH = REPORTS_DIR / "vae_test_summary.csv"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "vae_test_predictions.csv"
TEST_METRICS_PATH = REPORTS_DIR / "vae_test_metrics.csv"
TEST_DIFFS_PATH = REPORTS_DIR / "vae_test_differences.csv"
FIGURE_PATH = FIGURES_DIR / "vae_test_overview.png"

# the MTL input chosen on validation, the "MTL MLP" of compare_test_all_models.py
MTL_REFERENCE_INPUT = "wilcoxon1000"
INPUT_ORDER = GRID["features"]
# validated categorical palette (dataviz reference instance, as in compare_test_all_models.py),
# fixed per entity; each arm also has its own marker, so identity is never color alone
ARM_STYLE = {
    "A": ("#2a78d6", "o", "VAE arm A (unsupervised)"),
    "B": ("#eb6834", "s", "VAE arm B (semi-supervised)"),
    "Blinear": ("#6250d6", "D", "VAE arm Blinear (semi-supervised, linear heads)"),
    "C": ("#1baf7a", "^", "PCA control (latent size of the finalist)"),
}
MTL_COLOR = "#eda100"

app = typer.Typer()


def vae_label(arm: str, features: str) -> str:
    return f"VAE-{arm} {features}"


def pca_label(latent: int, features: str) -> str:
    return f"PCA-{latent} {features}"


def mtl_label(features: str) -> str:
    return f"MTL MLP {features}"


def pick_finalists(sweep: pd.DataFrame) -> pd.DataFrame:
    """Best setting per VAE arm (A, B, Blinear) and input: one row per finalist, with its run names.

    Same two-step average as sweep_vae.summarize: mean over the five biomarkers within each
    run, then mean over seeds. Failed runs are left out.
    """
    ok = sweep[(sweep["status"] == "ok") & sweep["target"].isin(SCORED_TARGETS)]
    ok = ok[ok["arm"].isin(VAE_ARMS)]
    # average over the five biomarkers first, then over seeds
    per_run = ok.groupby([*SETTING_COLS, "run_name"])["roc_auc"].mean().reset_index()
    per_setting = (
        per_run.groupby(SETTING_COLS)
        .agg(val_auc=("roc_auc", "mean"), runs=("run_name", list))
        .reset_index()
        .sort_values("val_auc", ascending=False)
    )
    # best setting per arm and input makes the cut
    finalists = per_setting.groupby(["arm", "features"], as_index=False).first()
    logger.info(
        "finalists (validation mean ROC-AUC over seeds):\n"
        + finalists.drop(columns="runs").round(4).to_string(index=False)
    )
    return finalists


def configs_for(sweep: pd.DataFrame, run_names: list[str]) -> list[VAEConfig]:
    """Rebuild each run's VAEConfig from the sweep's stored columns."""
    fields = VAEConfig.__dataclass_fields__
    rows = sweep[sweep["run_name"].isin(run_names)].drop_duplicates("run_name")
    out = []
    for _, row in rows.iterrows():
        kwargs = {k: row[k] for k in fields}
        # stored as text, e.g. "(500, 100)"
        kwargs["hidden"] = tuple(int(s) for s in kwargs["hidden"].strip("()").split(",") if s)
        kwargs["heads"] = tuple(int(s) for s in kwargs["heads"].strip("()").split(",") if s)
        kwargs["run_name"] = ""
        # pandas returns numpy scalars, and int columns come back as float when other rows
        # (the PCA controls) leave them empty: cast each field back to its declared type
        kwargs = {k: v.item() if hasattr(v, "item") else v for k, v in kwargs.items()}
        for k, field in fields.items():
            if field.type in (int, float, bool, str) and k in kwargs:
                kwargs[k] = field.type(kwargs[k])
        out.append(VAEConfig(**kwargs))
    return sorted(out, key=lambda c: c.seed)


def vae_for(cfg: VAEConfig, features_dir: Path, models_dir: Path, device: torch.device):
    """(model, {target: probe}): the saved run if present, else retrain and save it."""
    run_dir = models_dir / cfg.name()
    # reuse the saved model if there is one, otherwise retrain with the same seed
    if (run_dir / "model.pt").exists() and (run_dir / "probe.joblib").exists():
        model, _, probes = load_vae(run_dir, device)
        logger.info(f"loaded {run_dir}")
        return model, probes
    logger.info(f"no saved model for {cfg.name()}, retraining")
    result = train(cfg, features_dir, models_dir, save=True)
    probes = {t: p["model"] for t, p in result["probes"].items()}
    return result["model"].to(device).eval(), probes


def score(
    probs: dict, y_test: pd.DataFrame, label: str, run: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metrics rows, prediction rows) for one model run on the test tumors."""
    metrics = (
        evaluate_biomarkers(probs, y_test, PROBE_TASKS).reset_index().assign(model=label, **run)
    )
    preds = flatten_probabilities(probs, PROBE_TASKS, y_test.index).assign(model=label, **run)
    mean_auc = metrics.set_index("target").loc[SCORED_TARGETS, "roc_auc"].mean()
    logger.info(f"{run['run_name']} | mean test AUC {mean_auc:.3f}")
    return metrics, preds


def paired_differences(
    pairs: list[tuple[str, str, str]], point: dict, draws: dict
) -> pd.DataFrame:
    """Paired bootstrap CI of (a - b) for each planned (kind, a, b)."""
    rows = []
    for kind, a, b in pairs:
        for t in [*TARGETS, "mean"]:
            for m in METRICS:
                diff = draws[(a, t)][m] - draws[(b, t)][m]
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                rows.append(
                    {"kind": kind, "comparison": f"{a} - {b}", "target": t, "metric": m,
                     "difference": point[(a, t)][m] - point[(b, t)][m],
                     "ci_low": lo, "ci_high": hi, "excludes_zero": lo > 0 or hi < 0}
                )  # fmt: skip
    return pd.DataFrame(rows)


def plot_overview(
    cis: pd.DataFrame, finalists: pd.DataFrame, mtl_ref: str | None, n_boot: int, path: Path
) -> None:
    """Mean of the five biomarkers per input: each VAE arm and the PCA control, with 95% CIs.
    The MTL MLP finalist is a horizontal line with its CI as a band."""
    plt.switch_backend("Agg")
    mean = cis[cis["target"] == "mean"].set_index(["model", "metric"])
    inputs = [f for f in INPUT_ORDER if f in set(finalists["features"])]
    panels = {"roc_auc": "Test ROC-AUC", "balanced_accuracy": "Test balanced accuracy"}
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(inputs))
    for ax, (metric, title) in zip(axes, panels.items()):
        style_axis(ax)
        if mtl_ref is not None:
            est, lo, hi = mean.loc[(mtl_ref, metric), ["estimate", "ci_low", "ci_high"]]
            ax.axhspan(lo, hi, color=MTL_COLOR, alpha=0.15, linewidth=0)
            ax.axhline(est, color=MTL_COLOR, linewidth=2, label=f"{mtl_ref} (95% CI band)")
        arms = [a for a in VAE_ARMS if a in set(finalists["arm"])] + ["C"]
        offsets = np.linspace(-0.27, 0.27, len(arms)) if len(arms) > 2 else [-0.15, 0.15]
        for arm, offset in zip(arms, offsets):
            color, marker, name = ARM_STYLE[arm]
            xs, ys, los, his = [], [], [], []
            for i, f in enumerate(inputs):
                fin = finalists[finalists["features"] == f].set_index("arm")
                if arm == "C":
                    # one point per distinct finalist latent size for this input
                    latents = sorted(set(fin["latent"]))
                    labels = [pca_label(z, f) for z in latents]
                    shifts = np.linspace(-0.04, 0.04, len(latents)) if len(latents) > 1 else [0]
                else:
                    labels, shifts = [vae_label(arm, f)], [0]
                for lab, s in zip(labels, shifts):
                    est, lo, hi = mean.loc[(lab, metric), ["estimate", "ci_low", "ci_high"]]
                    xs.append(i + offset + s)
                    ys.append(est)
                    los.append(est - lo)
                    his.append(hi - est)
            ax.errorbar(
                xs, ys, yerr=[los, his], fmt=marker, color=color, markersize=8, capsize=3,
                elinewidth=1.2, markeredgecolor=SURFACE, markeredgewidth=1.2, label=name,
            )  # fmt: skip
        ax.set_xticks(x, inputs)
        ax.set_xlim(-0.5, len(inputs) - 0.5)
        ax.set_xlabel("Input", color=INK_2, fontsize=9)
        ax.set_title(f"{title}, mean of the five biomarkers", color=INK, fontsize=11)
    axes[0].set_ylabel("Score", color=INK_2, fontsize=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=min(len(names), 3), frameon=False,
               fontsize=9)  # fmt: skip
    fig.suptitle(
        "VAE finalists on the held-out test set (GSE81538, n = 405)\n"
        "Points: mean over 3 seeds (PCA control: 1 deterministic run). Error bars: 95% "
        f"bootstrap CI over test tumors ({n_boot:,} resamples).",
        x=0.01, ha="left", color=INK, fontsize=11,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.11, 1, 0.88))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


@app.command()
def main(
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples.")] = N_BOOT,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Replace existing VAE test results (pass --no-overwrite to fail instead)."
        ),
    ] = True,
    sweep_results_path: Path = RESULTS_PATH,
    mtl_predictions_path: Path = MTL_PREDICTIONS_PATH,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = VAE_MODELS_DIR,
    results_path: Path = TEST_RESULTS_PATH,
    summary_path: Path = TEST_SUMMARY_PATH,
    predictions_path: Path = TEST_PREDICTIONS_PATH,
    metrics_path: Path = TEST_METRICS_PATH,
    diffs_path: Path = TEST_DIFFS_PATH,
    figure_path: Path = FIGURE_PATH,
):
    if not sweep_results_path.exists():
        raise typer.BadParameter(f"{sweep_results_path} not found: run sweep_vae.py first")
    if results_path.exists():
        if not overwrite:
            raise typer.BadParameter(
                f"{results_path.name} already exists: the test set is scored once. "
                "Omit --no-overwrite only if the earlier run may be replaced."
            )
        logger.warning(
            f"{results_path.name} already exists and will be replaced (pass --no-overwrite to keep it)."
        )
    sweep = pd.read_csv(sweep_results_path)
    finalists = pick_finalists(sweep)
    device = pick_device()

    metric_rows, pred_rows = [], []
    for _, fin in finalists.iterrows():
        label = vae_label(fin["arm"], fin["features"])
        X_test, y_test = load_features(fin["features"], features_dir)["test"]
        X_test_t = torch.from_numpy(X_test).to(device)
        for cfg in configs_for(sweep, fin["runs"]):
            model, probes = vae_for(cfg, features_dir, models_dir, device)
            # score on mu, no sampling, same as on validation
            Z = encode_mu(model.to(device), X_test_t)
            # same linear probe for every arm, so the comparison is fair
            probs = {t: probe_proba(probes[t], Z, t) for t in PROBE_TASKS}
            run = {"arm": cfg.arm, "features": cfg.features, "latent": cfg.latent,
                   "beta": cfg.beta, "seed": cfg.seed, "run_name": cfg.name(),
                   "val_score": fin["val_auc"]}  # fmt: skip
            m, p = score(probs, y_test, label, run)
            metric_rows.append(m)
            pred_rows.append(p)

    # arm C at each finalist's latent size (deterministic: one run)
    for f, z in sorted(set(zip(finalists["features"], finalists["latent"]))):
        control = pca_control(f, int(z), features_dir)
        X_test, y_test = load_features(f, features_dir)["test"]
        # project test tumors with the PCA fit on training tumors
        Z = control["pca"].transform(X_test)
        probs = {t: probe_proba(p["model"], Z, t) for t, p in control["probes"].items()}
        run = {"arm": "C", "features": f, "latent": int(z), "beta": np.nan,
               "seed": RANDOM_SEED, "run_name": f"{f}_armC_z{int(z)}",
               "val_score": control["val_score"]}  # fmt: skip
        m, p = score(probs, y_test, pca_label(int(z), f), run)
        metric_rows.append(m)
        pred_rows.append(p)

    results = pd.concat(metric_rows, ignore_index=True)
    predictions = pd.concat(pred_rows)
    summary = results.groupby(["model", "target"])[
        ["roc_auc", "balanced_accuracy", "macro_f1"]
    ].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path)
    predictions.to_csv(predictions_path, index_label="sample")
    logger.success(f"saved {results_path.name}, {summary_path.name}, {predictions_path.name}")

    # paired bootstrap, VAE and MTL on the same draws ----
    labels = load_test_labels(features_dir)
    models = {}
    for label, p in predictions.groupby("model"):
        models[label] = per_seed(p, labels)
        # sanity check: the bootstrap inputs match the metrics we just saved
        check_reproduces(models[label], results[results["model"] == label], label, 1e-9)
    mtl_ref = None
    if mtl_predictions_path.exists():
        for f, model in load_mtl(mtl_predictions_path, labels).items():
            if f in INPUT_ORDER:
                models[mtl_label(f)] = model
        mtl_ref = (
            mtl_label(MTL_REFERENCE_INPUT) if mtl_label(MTL_REFERENCE_INPUT) in models else None
        )
    else:
        logger.warning(f"{mtl_predictions_path} not found: MTL comparisons left out")

    # every model is scored on the same bootstrap draws, so differences are paired
    point, draws = bootstrap(models, labels, n_boot, RANDOM_SEED)
    cis = ci_table({m: m for m in models}, point, draws, "model")
    cis.to_csv(metrics_path, index=False)

    pairs = []
    for f in [f for f in INPUT_ORDER if f in set(finalists["features"])]:
        fin = finalists[finalists["features"] == f].set_index("arm")
        arms = [a for a in VAE_ARMS if a in fin.index]
        label = {arm: vae_label(arm, f) for arm in arms}
        # supervised vs unsupervised: do the labels help?
        for sup in ("B", "Blinear"):
            if sup in label and "A" in label:
                pairs.append(("ablation", label[sup], label["A"]))
        # linear vs MLP heads
        if "B" in label and "Blinear" in label:
            pairs.append(("heads", label["Blinear"], label["B"]))
        # does the VAE beat plain PCA of the same size?
        for arm in arms:
            pairs.append(("vae_vs_pca", label[arm], pca_label(int(fin.loc[arm, "latent"]), f)))
        # and how does it stack up against the MTL MLP?
        for mtl in sorted({mtl_ref, mtl_label(f)} - {None}):
            if mtl in models:
                pairs += [("vae_vs_mtl", label[arm], mtl) for arm in arms]
    diffs = paired_differences(pairs, point, draws)
    diffs.to_csv(diffs_path, index=False)
    plot_overview(cis, finalists, mtl_ref, n_boot, figure_path)
    logger.success(f"saved {metrics_path.name}, {diffs_path.name}, {figure_path.name}")

    show = cis[(cis["target"] == "mean") & (cis["metric"] == "roc_auc")].set_index("model")
    print("\nMean test ROC-AUC of the five biomarkers (estimate [95% CI]):")
    for model, row in show.sort_values("estimate", ascending=False).iterrows():
        print(f"  {model:<32} {row['estimate']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]")
    key = diffs[(diffs["target"] == "mean") & (diffs["metric"] == "roc_auc")]
    print("\nPlanned differences, mean test ROC-AUC (95% CI; * = excludes 0):")
    for _, row in key.iterrows():
        star = "*" if row["excludes_zero"] else " "
        print(f"  {star} {row['comparison']:<56} {row['difference']:+.3f} "
              f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]")  # fmt: skip


if __name__ == "__main__":
    app()
