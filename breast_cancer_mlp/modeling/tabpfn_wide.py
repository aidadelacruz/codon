"""Deep model 3: TabPFN-Wide, a pretrained transformer that classifies by in-context learning.

    uv run python breast_cancer_mlp/modeling/tabpfn_wide.py --features wilcoxon1000
    uv run python breast_cancer_mlp/modeling/tabpfn_wide.py --features wilcoxon1000_sw --model v2
    uv run python breast_cancer_mlp/modeling/tabpfn_wide.py --targets er,ki67      # a subset

There is no training loop. For each biomarker, the labeled GSE96058 training tumors are the
"context" (the model's training set, read in one forward pass) and the validation tumors are the
queries. The network's weights stay frozen; the only things we choose are the checkpoint, the
input representation and the context.

Decisions (docs/decisions.md, section 7):
- One model per biomarker. TabPFN predicts one target at a time, so missing labels are handled by
  leaving those tumors out of that target's context, never by imputing them.
- Inputs come from features.py unchanged (gene ranking and z-scoring fit on training tumors only),
  so TabPFN sees exactly what the MLPs see. TabPFN's own preprocessing is also fit on the context
  (= training tumors) only, so nothing from validation or test leaks in.
- n_estimators=1 and features_per_group=1: one token per gene, required for label attention.
- Seeds 42/43/44 set TabPFN's random_state. Weights are frozen, so the spread across seeds measures
  inference randomness (preprocessing), not training randomness. Report it as such.
- The held-out GSE81538 cohort is only scored with --split test, once, after models are frozen.

Outputs (both rewritten after every fit, so an interrupted run keeps what finished; rerunning
the same command skips the (target, seed) pairs already saved):
    reports/4.0_tabpfn_<model>_<features>_<split>.csv              one row per (target, seed)
    reports/4.0_tabpfn_<model>_<features>_<split>_predictions.csv  per-tumor probabilities, in
        the layout compare_test_all_models.py reads (as 1.0_test_predictions.csv):
        sample, er, pgr, her2, ki67, grade_1, grade_2, grade_3, model, features, seed

Metrics match compare_test_all_models.py: binary targets use threshold 0.5; grade uses the argmax class
and one-vs-rest macro ROC-AUC; for grade, sensitivity is mean recall and specificity the mean
one-vs-rest specificity.

Drafted with Claude (Anthropic); reviewed and edited by Brandon. See docs/ai-usage.md.
Built with PriorLabs-TabPFN (required attribution under the Prior Labs License).
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import typer

from breast_cancer_mlp.config import REPORTS_DIR
from breast_cancer_mlp.features import BINARY_TARGETS, load_features

TARGETS = BINARY_TARGETS + ["grade"]  # er, pgr, her2, ki67, grade (pam50 is not scored)
SEEDS = (42, 43, 44)
MODELS = ("wide-v2-5k", "v2")  # ablation: continued wide pretraining vs original TabPFN v2
GRADES = (1, 2, 3)
PROB_COLUMNS = BINARY_TARGETS + [f"grade_{g}" for g in GRADES]
THRESHOLD = 0.5

app = typer.Typer()


def make_classifier(model: str, seed: int, device: str, attention: bool = False):
    """A fresh, unfitted TabPFN-Wide classifier. Imported lazily so the rest of the repo
    (CI, the XGBoost pipeline) does not need the package installed."""
    from tabpfnwide.classifier import TabPFNWideClassifier

    #  A new classifier for every (biomarker, seed) pair
    # .fit() just stores the labeled training tumors as the context
    #  and .predict_proba() reads that context in one forward pass with frozen weights.
    return TabPFNWideClassifier(
        model_name=model,
        device=device,
        n_estimators=1,
        features_per_group=1,
        random_state=seed,
        save_attention_maps="label" if attention else False,
        # Our inputs are continuous z-scores; stop TabPFN treating low-cardinality genes as
        # categorical, which would make scores depend on column order (tabpfnwide README).
        inference_config={"MIN_UNIQUE_FOR_NUMERICAL_FEATURES": 1},
    )


def observed(X: np.ndarray, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Rows with a label for this target; missing labels are excluded, not imputed."""
    keep = y.notna().to_numpy()
    return X[keep], y[keep].astype(int).to_numpy()


def score(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """ROC-AUC for a binary target; macro one-vs-rest ROC-AUC for 3-class grade."""
    if len(classes) == 2:
        return roc_auc_score(y_true, proba[:, 1])
    return roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes)


def class_metrics(y: np.ndarray, pred: np.ndarray, classes: list[int]) -> dict:
    """Balanced accuracy, macro F1, sensitivity and specificity, as in compare_test_all_models.py."""
    # `pred` is a hard class per tumor (binary: probability >= 0.5; grade: most probable
    # class), so unlike ROC-AUC these metrics depend on the cutoff.
    recall, spec, f1 = [], [], []
    for c in classes:
        # Treat class c as "positive" and every other class as "negative" (one-vs-rest),
        # then count the four confusion-matrix cells for that view.
        tp = np.sum((pred == c) & (y == c))  # True Positive
        fn = np.sum((pred != c) & (y == c))  # False Negative
        fp = np.sum((pred == c) & (y != c))  # False Positive
        tn = np.sum((pred != c) & (y != c))  # True Negative
        recall.append(tp / (tp + fn) if tp + fn else np.nan)
        spec.append(tn / (tn + fp) if tn + fp else np.nan)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    binary = len(classes) == 2
    return {
        # Mean recall over classes
        "balanced_accuracy": float(np.mean(recall)),
        # Unweighted mean F1 over classes
        "macro_f1": float(np.mean(f1)),
        # Binary: sensitivity = recall of the positive class
        "sensitivity": float(recall[1] if binary else np.mean(recall)),
        #  Binary: specificity for the positive class
        "specificity": float(spec[1] if binary else np.mean(spec)),
    }


def target_metrics(target: str, y: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict:
    """ROC-AUC plus the threshold metrics for one target's labeled evaluation tumors."""
    auc = score(y, proba, classes)
    if target == "grade":
        pred = np.asarray(classes)[proba.argmax(axis=1)]
        return {"roc_auc": auc, **class_metrics(y, pred, list(GRADES))}
    pred = (proba[:, list(classes).index(1)] >= THRESHOLD).astype(int)
    return {"roc_auc": auc, **class_metrics(y, pred, [0, 1])}


def output_paths(model: str, features: str, split: str) -> tuple[Path, Path]:
    stem = f"4.0_tabpfn_{model}_{features}_{split}"
    return REPORTS_DIR / f"{stem}.csv", REPORTS_DIR / f"{stem}_predictions.csv"


def load_previous(results_path: Path, preds_path: Path, samples: pd.Index):
    """Rows and predictions saved by an earlier, possibly interrupted, run of the same command."""
    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    index = pd.MultiIndex.from_product([SEEDS, samples], names=["seed", "sample"])
    preds = pd.DataFrame(np.nan, index=index, columns=PROB_COLUMNS)
    if preds_path.exists():
        saved = pd.read_csv(preds_path).set_index(["seed", "sample"])[PROB_COLUMNS]
        preds.update(saved)
    return results, preds


def evaluate(
    features: str,
    model: str,
    split: str,
    device: str,
    targets: list[str] = TARGETS,
    fresh: bool = False,
) -> pd.DataFrame:
    """Fit each (target, seed) on the training context and score `split`; saves as it goes."""
    data = load_features(features)
    X_ctx, y_ctx = data["train"]
    X_eval, y_eval = data[split]
    results_path, preds_path = output_paths(model, features, split)
    if fresh:
        results_path.unlink(missing_ok=True)
        preds_path.unlink(missing_ok=True)
    results, preds = load_previous(results_path, preds_path, y_eval.index)
    done = set(zip(results.get("target", []), results.get("seed", [])))

    for target in targets:
        Xc, yc = observed(X_ctx, y_ctx[target])
        labeled = y_eval[target].notna().to_numpy()
        ye = y_eval.loc[labeled, target].astype(int).to_numpy()
        for seed in SEEDS:
            if (target, seed) in done:
                logger.info(f"{target} seed {seed}: already saved, skipping")
                continue
            clf = make_classifier(model, seed, device).fit(Xc, yc)
            proba = clf.predict_proba(X_eval)  # every tumor; metrics use the labeled ones
            metrics = target_metrics(target, ye, proba[labeled], clf.classes_)
            row = {"model": model, "features": features, "split": split, "target": target,
                   "seed": seed, "n_context": len(yc), "n_eval": len(ye), **metrics}  # fmt: skip
            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

            if target == "grade":
                for i, g in enumerate(clf.classes_):
                    preds.loc[seed, f"grade_{g}"] = proba[:, i]
            else:
                preds.loc[seed, target] = proba[:, list(clf.classes_).index(1)]

            results.to_csv(results_path, index=False)
            preds.assign(model=model, features=features).reset_index().to_csv(
                preds_path, index=False
            )
            logger.info(
                f"{model} {features} {target} seed {seed}: {split} ROC-AUC "
                f"{metrics['roc_auc']:.4f}, balanced accuracy {metrics['balanced_accuracy']:.4f}"
            )
    return results


def permutation_importance(
    clf, X: np.ndarray, y: np.ndarray, genes: list[int], repeats: int = 5, seed: int = 42
) -> pd.DataFrame:
    """AUC drop when one gene is shuffled across the evaluation tumors (context unchanged).

    `clf` is already fitted on the context; use fit_mode="fit_with_cache" when building it so
    each call reuses the context instead of re-encoding it."""
    rng = np.random.default_rng(seed)
    base = score(y, clf.predict_proba(X), clf.classes_)
    rows = []
    for g in genes:
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, g] = rng.permutation(Xp[:, g])
            drops.append(base - score(y, clf.predict_proba(Xp), clf.classes_))
        rows.append({"gene": g, "drop_mean": np.mean(drops), "drop_sd": np.std(drops, ddof=1)})
    return pd.DataFrame(rows).sort_values("drop_mean", ascending=False)


def crossfit_embeddings(
    model: str, X: np.ndarray, y: np.ndarray, device: str, seed: int = 42, folds: int = 5
) -> np.ndarray:
    """Training-tumor embeddings where no tumor is embedded while its own label is in context.

    For a linear probe: each fold is embedded as queries with the other folds as context."""

    # Purpose: get TabPFN's internal vector representation ("embedding") of every training
    # tumor, so a simple linear model (the probe) can test what information it encodes,
    # e.g. whether the ER model's embeddings also separate HER2 or PAM50 subtypes.
    # a tumor that is in the context has its own label in the input. Through sample attention its embedding can carry that label, and a probe would look
    # near-perfect for the wrong reason.
    # So no tumor is ever embedded while its own label is in the context.
    out = None
    for ctx, held in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        clf = make_classifier(model, seed, device).fit(X[ctx], y[ctx])
        # Embed the held-out part as queries ("test" rows): their labels are NOT in the input
        emb = np.asarray(clf.get_embeddings(X[held], data_source="test"))[0]  # (rows, dim)
        out = np.zeros((len(y), emb.shape[1]), dtype=np.float32) if out is None else out
        out[held] = emb
    return out


@app.command()
def main(
    features: str = typer.Option("wilcoxon1000", help="all, wilcoxon1000, each optionally _sw"),
    model: str = typer.Option("wide-v2-5k", help=f"one of {MODELS}"),
    split: str = typer.Option("val", help="val for every choice; test only once, after freeze"),
    device: str = typer.Option("cuda", help="cuda, cpu, or mps (mps untested)"),
    targets: str = typer.Option(",".join(TARGETS), help="comma-separated subset, e.g. er,ki67"),
    fresh: bool = typer.Option(False, help="delete this command's saved results and start over"),
):
    if model not in MODELS:
        raise typer.BadParameter(f"model must be one of {MODELS}")
    chosen = [t.strip() for t in targets.split(",") if t.strip()]
    unknown = sorted(set(chosen) - set(TARGETS))
    if unknown:
        raise typer.BadParameter(f"unknown targets {unknown}; choose from {TARGETS}")
    if split == "test":
        logger.warning("Scoring the held-out GSE81538 cohort. Do this once, after freezing.")
    results = evaluate(features, model, split, device, chosen, fresh)
    results_path, preds_path = output_paths(model, features, split)
    summary = results.groupby("target")[["roc_auc", "balanced_accuracy"]].agg(["mean", "std"])
    logger.success(
        f"Saved {results_path.name} and {preds_path.name}\n{summary.round(4)}\n"
        f"Mean ROC-AUC over the targets run: {summary[('roc_auc', 'mean')].mean():.4f}"
    )


if __name__ == "__main__":
    app()
