"""Survival analysis of model-pathology disagreement, repeating Brueffer 2018's key analysis.

    make survival_analysis_mtl                       # best sweep setting, 5 folds x its seeds
    uv run python breast_cancer_mlp/modeling/survival_analysis_mtl.py --setting <name>

A separate statistical analysis after training, as in Brueffer 2018, Chen 2023 and Zhang
2026: the model never sees survival. The question is Brueffer's: among tumors pathology
calls positive, do the ones our model calls negative have worse overall survival?

Why cross-fitting. Brueffer trained on the 405 GSE81538 tumors and scored all 3,273
GSE96058 tumors, so every patient in the survival analysis was unseen by the model.
Overall survival exists only in GSE96058, and we trained on it, so predictions on our own
training tumors would mostly copy their labels and hide disagreement. Instead every
GSE96058 tumor (train + val) gets an out-of-fold prediction:
    1. split GSE96058 into N_FOLDS folds, stratified on ER and death
    2. for each fold, re-fit the input (gene ranking / scaling / PCA, features.fit_input)
       and train the model on the other folds, early-stopping on an inner 20% of them
    3. predict the held-out fold; average the probabilities over the setting's seeds
The test set (GSE81538) is not used: it has no survival data.

Comparisons (Brueffer 2018, Fig. 3), each pathology-positive group split into
concordant (model agrees) vs discordant (model disagrees):
    hormone   pathology ER+ and PgR+     discordant: model ER- or PgR-  (primary analysis)
    her2      pathology HER2-            discordant: model HER2+
    ki67      pathology Ki67-high        discordant: model Ki67-low
    grade     pathology grade 1 or 2     discordant: model grade 3
in four treatment groups: all, no systemic therapy, endocrine therapy only, chemotherapy
(+/- endocrine; GEO has no trastuzumab column). Model calls use the 0.5 cut-off fixed in
the sweep, not one tuned on survival.

Statistics: Kaplan-Meier with log-rank test; Cox hazard ratio for discordant vs concordant,
unadjusted and adjusted for age, tumor size, lymph-node status and the other pathology
markers (Brueffer's covariates; complete cases). Endpoint: overall survival.

The pre-specified primary test is hormone / endocrine therapy only, Brueffer's headline
result (HR 2.64; adjusted HR 2.45). The other 15 cells are exploratory: p-values are
unadjusted (as in Zhang 2026) and should be read with that in mind.

Outputs:
    models/mtl/crossfit/<setting>/         fold inputs and models (reused by gene_analysis_mtl.py)
    models/mtl/crossfit/<setting>/oof_predictions.csv   out-of-fold probabilities + fold
    reports/mtl_survival_results_<input>.csv     one row per comparison x treatment group
    reports/figures/mtl_survival_km_<input>.png  Kaplan-Meier grid (rows: comparisons, columns:
                                                 treatment)
    <input> is the setting's input (e.g. all, wilcoxon1000), so runs on different inputs sit
    side by side instead of overwriting each other.
"""

from dataclasses import replace
from pathlib import Path
from typing import Annotated

import joblib
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError
from lifelines.statistics import logrank_test
from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
import typer

from breast_cancer_mlp.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import TARGETS, fit_input, transform_input
from breast_cancer_mlp.modeling.held_out_test_mtl import (
    flatten_probabilities,
    pick_finalists,
    setting_name,
)
from breast_cancer_mlp.modeling.mtl import to_probabilities
from breast_cancer_mlp.modeling.sweep_mtl import RESULTS_PATH
from breast_cancer_mlp.modeling.train_mtl import (
    MTL_MODELS_DIR,
    TrainConfig,
    load_model,
    pick_device,
    predict_logits,
    train_arrays,
)
from breast_cancer_mlp.split import column_groups, load_split

CROSSFIT_DIR = MTL_MODELS_DIR / "crossfit"
SURVIVAL_RESULTS_PATH = REPORTS_DIR / "mtl_survival_results.csv"
KM_FIGURE_PATH = FIGURES_DIR / "mtl_survival_km.png"
N_FOLDS = 5
# share of the training folds held back for early stopping inside each fold
INNER_VAL_FRACTION = 0.2
# probability cut-off for a positive model call (same as the sweep's metrics)
THRESHOLD = 0.5
# Cox models are skipped when the discordant group has fewer deaths than this
MIN_DISCORDANT_EVENTS = 3
PRIMARY = ("hormone", "endocrine_only")

# survival and treatment columns as GEO names them (GSE96058 series matrix)
TIME, EVENT = "overall_survival_days", "overall_survival_event"
CLINICAL_COVARIATES = ["age_at_diagnosis", "tumor_size", "node_positive"]

# colors: concordant = categorical slot 1 (blue), discordant = slot 2 (orange); validated
# for color-vision deficiency. Discordant is also dashed, so groups never rely on color alone.
COLORS = {"concordant": "#2a78d6", "discordant": "#eb6834"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

app = typer.Typer()


# ---------------------------------------------------------------- cross-fitting


def load_cohort() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """GSE96058 (our train + val tumors): raw genes, pathology labels, clinical columns."""
    train, val, _ = load_split()
    cohort = pd.concat([train, val])
    _, clinical, genes = column_groups(train)
    return cohort[genes], cohort[TARGETS], cohort[clinical]


def make_folds(labels: pd.DataFrame, clinical: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.Series:
    """Fold number per tumor, stratified on ER (missing as its own class) and death, so each
    fold has a similar share of ER- tumors and of events."""
    key = labels["er"].fillna(-1).astype(int).astype(str) + "_" + clinical[EVENT].astype(str)
    folds = pd.Series(-1, index=labels.index, name="fold")
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, held_out) in enumerate(splitter.split(labels, key)):
        folds.iloc[held_out] = k
    return folds


def fold_dir(setting_dir: Path, k: int) -> Path:
    return setting_dir / f"fold{k}"


def crossfit(
    configs: list[TrainConfig], setting_dir: Path, cohort: tuple | None = None
) -> pd.DataFrame:
    """Out-of-fold probabilities for every GSE96058 tumor (mean over the configs' seeds).

    Fold inputs and models are saved under setting_dir and reused on the next call, so a
    stopped run resumes and gene_analysis_mtl.py can load the same models.
    """
    X, labels, clinical = cohort or load_cohort()
    setting_dir.mkdir(parents=True, exist_ok=True)
    folds_path = setting_dir / "folds.csv"
    if folds_path.exists():
        folds = pd.read_csv(folds_path, index_col="sample")["fold"].reindex(labels.index)
    else:
        folds = make_folds(labels, clinical)
        folds.to_csv(folds_path, index_label="sample")

    device = pick_device()
    predictions = []
    for k in range(N_FOLDS):
        held_out = folds.index[folds == k]
        fit_ids = folds.index[folds != k]
        fdir = fold_dir(setting_dir, k)
        fdir.mkdir(exist_ok=True)

        # inner split of the training folds, used only for early stopping
        er_key = labels.loc[fit_ids, "er"].fillna(-1)
        inner_train, inner_val = train_test_split(
            fit_ids, test_size=INNER_VAL_FRACTION, stratify=er_key, random_state=RANDOM_SEED + k
        )

        # input fitted on this fold's training tumors only (no held-out tumor leaks in)
        input_path = fdir / "input.joblib"
        if input_path.exists():
            fitted = joblib.load(input_path)
        else:
            logger.info(f"fold {k}: fitting input {configs[0].features}")
            fitted = fit_input(configs[0].features, X.loc[inner_train], labels.loc[inner_train])
            joblib.dump(fitted, input_path)
        X_held_out = torch.from_numpy(transform_input(fitted, X.loc[held_out])).to(device)

        fold_probs = []
        for cfg in configs:
            run_dir = fdir / f"seed{cfg.seed}"
            if (run_dir / "model.pt").exists():
                model, ckpt = load_model(run_dir, device)
                tasks = ckpt["tasks"]
            else:
                logger.info(f"fold {k}, seed {cfg.seed}: training")
                result = train_arrays(
                    replace(cfg, run_name=f"seed{cfg.seed}"),
                    transform_input(fitted, X.loc[inner_train]),
                    labels.loc[inner_train],
                    transform_input(fitted, X.loc[inner_val]),
                    labels.loc[inner_val],
                    out_dir=fdir,
                )
                model, tasks = result["model"].to(device).eval(), result["model"].tasks
            fold_probs.append(to_probabilities(predict_logits(model, X_held_out), tasks))

        # ensemble over seeds: mean probability per tumor
        mean_probs = {t: np.mean([p[t] for p in fold_probs], axis=0) for t in tasks}
        predictions.append(flatten_probabilities(mean_probs, tasks, held_out).assign(fold=k))

    oof = pd.concat(predictions).loc[labels.index]
    oof.to_csv(setting_dir / "oof_predictions.csv", index_label="sample")
    return oof


# ---------------------------------------------------------------- survival


def survival_table(
    oof: pd.DataFrame, labels: pd.DataFrame, clinical: pd.DataFrame
) -> pd.DataFrame:
    """One row per tumor: survival, treatment, covariates, pathology labels and model calls."""
    grade_cols = ["grade_1", "grade_2", "grade_3"]
    df = pd.DataFrame(
        {
            "years": clinical[TIME] / 365.25,
            "event": clinical[EVENT],
            "endocrine": clinical["endocrine_treated"],
            "chemo": clinical["chemo_treated"],
            "age_at_diagnosis": clinical["age_at_diagnosis"],
            "tumor_size": clinical["tumor_size"],
            "node_positive": clinical["lymph_node_status"].map(
                {"NodePositive": 1.0, "NodeNegative": 0.0}
            ),
        }
    )
    for t in ["er", "pgr", "her2", "ki67", "grade"]:
        df[t] = labels[t]
    for t in ["er", "pgr", "her2", "ki67"]:
        df[f"model_{t}"] = (oof[t] >= THRESHOLD).astype(float)
    df["model_grade"] = oof[grade_cols].to_numpy().argmax(axis=1) + 1.0
    return df


# pathology-positive group, discordant call, and the pathology covariates for adjustment
COMPARISONS = {
    "hormone": (
        lambda d: (d["er"] == 1) & (d["pgr"] == 1),
        lambda d: (d["model_er"] == 0) | (d["model_pgr"] == 0),
        ["her2", "grade"],
    ),
    "her2": (
        lambda d: d["her2"] == 0,
        lambda d: d["model_her2"] == 1,
        ["er", "pgr", "grade"],
    ),
    "ki67": (
        lambda d: d["ki67"] == 1,
        lambda d: d["model_ki67"] == 0,
        ["er", "pgr", "her2", "grade"],
    ),
    "grade": (
        lambda d: d["grade"].isin([1, 2]),
        lambda d: d["model_grade"] == 3,
        ["er", "pgr", "her2"],
    ),
}
TREATMENTS = {
    "all": lambda d: pd.Series(True, index=d.index),
    "no_systemic": lambda d: (d["endocrine"] == 0) & (d["chemo"] == 0),
    "endocrine_only": lambda d: (d["endocrine"] == 1) & (d["chemo"] == 0),
    "chemo": lambda d: d["chemo"] == 1,
}
TREATMENT_TITLES = {
    "all": "All patients",
    "no_systemic": "No systemic therapy",
    "endocrine_only": "Endocrine therapy only",
    "chemo": "Chemotherapy (± endocrine)",
}
COMPARISON_TITLES = {
    "hormone": "Pathology ER+PgR+\ndiscordant = model ER− or PgR−",
    "her2": "Pathology HER2−\ndiscordant = model HER2+",
    "ki67": "Pathology Ki67-high\ndiscordant = model Ki67-low",
    "grade": "Pathology grade 1–2\ndiscordant = model grade 3",
}


def cox_hr(d: pd.DataFrame, covariates: list[str]) -> dict:
    """Hazard ratio of discordant vs concordant, optionally adjusted (complete cases)."""
    cols = ["years", "event", "discordant"] + covariates
    data = d[cols].dropna()
    # grade as categories (grade 1 = reference), the rest as given
    if "grade" in covariates:
        data = pd.get_dummies(data, columns=["grade"], drop_first=True, dtype=float)
    # drop covariates with no variation in this subgroup (e.g. ER in an ER+ group)
    data = data.loc[:, data.nunique() > 1]
    fit = CoxPHFitter().fit(data, "years", "event")
    row = fit.summary.loc["discordant"]
    return {
        "hr": row["exp(coef)"],
        "hr_low": row["exp(coef) lower 95%"],
        "hr_high": row["exp(coef) upper 95%"],
        "p": row["p"],
        "n": len(data),
    }


def analyse(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Log-rank and Cox results for every comparison x treatment cell, plus the cell data."""
    rows, cells = [], {}
    for comp, (positive, discordant, path_covs) in COMPARISONS.items():
        for treat, in_group in TREATMENTS.items():
            d = df[positive(df) & in_group(df)].copy()
            d["discordant"] = discordant(d).astype(float)
            cells[comp, treat] = d
            disc, conc = d[d["discordant"] == 1], d[d["discordant"] == 0]
            row = {
                "comparison": comp,
                "treatment": treat,
                "primary": (comp, treat) == PRIMARY,
                "n": len(d),
                "events": int(d["event"].sum()),
                "n_discordant": len(disc),
                "events_discordant": int(disc["event"].sum()),
            }
            if len(disc) and len(conc):
                row["logrank_p"] = logrank_test(
                    disc["years"], conc["years"], disc["event"], conc["event"]
                ).p_value
            if row["events_discordant"] >= MIN_DISCORDANT_EVENTS:
                for prefix, covs in [("", []), ("adj_", CLINICAL_COVARIATES + path_covs)]:
                    try:
                        res = cox_hr(d, covs)
                    except (ConvergenceError, np.linalg.LinAlgError) as err:  # small cells
                        logger.warning(
                            f"{comp}/{treat} {prefix or 'unadjusted '}Cox failed: {err}"
                        )
                        continue
                    row.update({f"{prefix}{k}": v for k, v in res.items()})
            rows.append(row)
    return pd.DataFrame(rows), cells


def plot_km(results: pd.DataFrame, cells: dict, path: Path) -> None:
    """Brueffer-style grid: rows = comparisons, columns = treatment groups."""
    # file output only, no window
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(
        len(COMPARISONS), len(TREATMENTS), figsize=(16, 15), sharex=True, sharey=True
    )
    fig.patch.set_facecolor("#fcfcfb")
    stats = results.set_index(["comparison", "treatment"])
    for i, comp in enumerate(COMPARISONS):
        for j, treat in enumerate(TREATMENTS):
            ax, d = axes[i, j], cells[comp, treat]
            ax.set_facecolor("#fcfcfb")
            for group, style in [("concordant", "-"), ("discordant", "--")]:
                g = d[d["discordant"] == (group == "discordant")]
                if len(g) == 0:
                    continue
                KaplanMeierFitter().fit(g["years"], g["event"]).plot_survival_function(
                    ax=ax,
                    ci_show=False,
                    color=COLORS[group],
                    linestyle=style,
                    linewidth=2,
                    label=f"{group} (n={len(g)}, deaths={int(g['event'].sum())})",
                )
            s = stats.loc[(comp, treat)]
            text = f"log-rank p = {s['logrank_p']:.3g}" if pd.notna(s.get("logrank_p")) else ""
            if pd.notna(s.get("hr")):
                text += f"\nHR {s['hr']:.2f} ({s['hr_low']:.2f}–{s['hr_high']:.2f})"
            if pd.notna(s.get("adj_hr")):
                text += (
                    f"\nadj. HR {s['adj_hr']:.2f} ({s['adj_hr_low']:.2f}–{s['adj_hr_high']:.2f})"
                )
            ax.text(0.03, 0.15, text, transform=ax.transAxes, va="bottom", fontsize=8.5, color=INK)
            ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelcolor=INK_MUTED)
            ax.set_ylim(0.4, 1.02)
            ax.grid(color=GRID, linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK_MUTED, labelsize=8)
            ax.set_xlabel("Years" if i == len(COMPARISONS) - 1 else "", color=INK_MUTED)
            if i == 0:
                title = TREATMENT_TITLES[treat]
                ax.set_title(
                    title + ("  (primary)" if (comp, treat) == PRIMARY else ""),
                    color=INK,
                    fontsize=10,
                )
            if j == 0:
                ax.set_ylabel(
                    COMPARISON_TITLES[comp] + "\n\nOverall survival", color=INK, fontsize=9
                )
    fig.suptitle(
        "Overall survival by model–pathology agreement (out-of-fold predictions, GSE96058)",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def with_input(path: Path, features: str) -> Path:
    """reports/x.csv -> reports/x_<features>.csv, so each input keeps its own outputs."""
    return path.with_stem(f"{path.stem}_{features}")


def resolve_setting(sweep_results_path: Path, setting: str | None) -> list[TrainConfig]:
    """TrainConfigs (one per seed) of the best sweep setting, or of the named one."""
    if not sweep_results_path.exists():
        raise typer.BadParameter(f"{sweep_results_path} not found: run sweep_mtl.py first")
    sweep = pd.read_csv(sweep_results_path)
    if setting:
        sweep = sweep[sweep["run_name"].map(setting_name) == setting]
        if sweep.empty:
            raise typer.BadParameter(f"setting {setting!r} is not in {sweep_results_path.name}")
    return pick_finalists(sweep, top=1)


@app.command()
def main(
    setting: Annotated[
        str | None, typer.Option(help="Sweep setting to use (default: best on validation).")
    ] = None,
    sweep_results_path: Path = RESULTS_PATH,
    crossfit_dir: Path = CROSSFIT_DIR,
    results_path: Annotated[
        Path | None, typer.Option(help="Default: mtl_survival_results_<input>.csv.")
    ] = None,
    figure_path: Annotated[
        Path | None, typer.Option(help="Default: mtl_survival_km_<input>.png.")
    ] = None,
):
    configs = resolve_setting(sweep_results_path, setting)
    results_path = results_path or with_input(SURVIVAL_RESULTS_PATH, configs[0].features)
    figure_path = figure_path or with_input(KM_FIGURE_PATH, configs[0].features)
    name = setting_name(configs[0].name())
    logger.info(f"setting {name}, seeds {[c.seed for c in configs]}")

    cohort = load_cohort()
    _, labels, clinical = cohort
    oof = crossfit(configs, crossfit_dir / name, cohort)

    results, cells = analyse(survival_table(oof, labels, clinical))
    results.insert(0, "setting", name)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    plot_km(results, cells, figure_path)
    logger.success(f"saved {results_path.name} and {figure_path.name}")

    show = [
        "comparison",
        "treatment",
        "n",
        "n_discordant",
        "events_discordant",
        "logrank_p",
        "hr",
        "hr_low",
        "hr_high",
        "adj_hr",
        "adj_hr_low",
        "adj_hr_high",
        "adj_p",
    ]
    print(results.reindex(columns=show).round(3).to_string(index=False))
    p = results[results["primary"]].iloc[0]
    print(
        f"\nPrimary (pathology ER+PgR+, endocrine therapy only): {p['n_discordant']} of {p['n']} "
        f"discordant; HR {p.get('hr', np.nan):.2f}, adjusted HR {p.get('adj_hr', np.nan):.2f} "
        f"(Brueffer 2018: 2.64 and 2.45)"
    )


if __name__ == "__main__":
    app()
