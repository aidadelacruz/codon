"""Unit tests for probe_mtl, sanity_checks_mtl, gene_analysis_mtl, and compare_test_all_models."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from breast_cancer_mlp.features import TARGETS
from breast_cancer_mlp.modeling.compare_test_all_models import (
    binary_ap,
    compute_grade_confusion_matrices,
    compute_per_class_metrics,
    extract_mtl_ablations,
)
from breast_cancer_mlp.modeling.gene_analysis_mtl import GeneSpaceModel, integrated_gradients
from breast_cancer_mlp.modeling.mtl import PAM50_CLASSES, MultiTaskMLP, task_specs
from breast_cancer_mlp.modeling.probe_mtl import (
    extract_embeddings,
    fit_linear_probes,
    score_linear_probes,
)
from breast_cancer_mlp.modeling.sanity_checks_mtl import (
    randomize_model_weights,
    safe_spearman,
    top_k_overlap,
)


def _toy_labels(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "er": rng.integers(0, 2, size=n).astype(float),
            "pgr": rng.integers(0, 2, size=n).astype(float),
            "her2": rng.integers(0, 2, size=n).astype(float),
            "ki67": rng.integers(0, 2, size=n).astype(float),
            "grade": rng.integers(1, 4, size=n).astype(float),
            "pam50": rng.choice(PAM50_CLASSES, size=n),
        }
    )
    # Ensure every class is present and inject missing labels
    df.iloc[0, :4] = [0.0, 0.0, 0.0, 0.0]
    df.iloc[1, :4] = [1.0, 1.0, 1.0, 1.0]
    df.loc[:2, "grade"] = [1.0, 2.0, 3.0]
    df.loc[:4, "pam50"] = PAM50_CLASSES
    df.loc[5, "ki67"] = np.nan
    return df


def test_linear_probes_fit_and_score_with_missing_labels():
    torch.manual_seed(0)
    tasks = task_specs(grade_head="softmax", pam50=False)
    model = MultiTaskMLP(n_inputs=12, tasks=tasks, shared=(16, 8), heads=(6, 4))
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(40, 12)).astype("float32")
    X_val = rng.normal(size=(20, 12)).astype("float32")
    y_train = _toy_labels(40, 1)
    y_val = _toy_labels(20, 2)

    z_train, _ = extract_embeddings(model, X_train, torch.device("cpu"))
    z_val, _ = extract_embeddings(model, X_val, torch.device("cpu"))
    assert z_train.shape == (40, 8)
    assert z_val.shape == (20, 8)

    probes, counts = fit_linear_probes(z_train, y_train, targets=TARGETS)
    assert counts["ki67"] == 39
    metrics_df, probs = score_linear_probes(probes, z_val, y_val)
    assert set(metrics_df.index) == set(TARGETS)
    assert probs["grade"].shape == (20, 3)
    assert probs["pam50"].shape == (20, 5)
    assert np.allclose(probs["grade"].sum(axis=1), 1.0)


def test_gene_space_pca_ig_and_weight_randomization():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(30, 10)).astype("float32")
    pipe = make_pipeline(StandardScaler(), PCA(n_components=4, random_state=42)).fit(raw)
    tasks = task_specs(grade_head="ordinal", pam50=False)
    model = MultiTaskMLP(n_inputs=4, tasks=tasks, shared=(12, 8), heads=(6, 4))

    f = GeneSpaceModel(model, pipe, torch.device("cpu")).eval()
    x_t = torch.tensor(raw[:5], dtype=torch.float32)
    ig, gap = integrated_gradients(f, x_t, f.mean, "er", steps=20)
    assert ig.shape == (5, 10)
    assert float(gap.abs().median()) < 1e-3

    probs = f.predict_probs(x_t)
    assert probs["grade"].shape == (5, 3)
    assert np.allclose(probs["grade"].sum(axis=1), 1.0)

    rand_model = randomize_model_weights(model, seed=99)
    assert not torch.allclose(model.shared[0].weight, rand_model.shared[0].weight)
    assert torch.allclose(rand_model.heads["grade"][-1].bias, torch.zeros(2))
    assert top_k_overlap(np.array([3.0, 2.0, 1.0, 0.0]), np.array([2.0, 3.0, 0.0, 1.0]), 2) == 1.0
    assert abs(safe_spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) + 1.0) < 1e-12


def test_compare_secondary_metrics_and_ablations(tmp_path):
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=50)
    p = rng.uniform(0, 1, size=50)
    p[:5] = 0.5
    assert abs(binary_ap(y, p) - average_precision_score(y, p)) < 1e-12

    y_grade = rng.integers(0, 3, size=30)
    p_grade = rng.dirichlet([1.0, 1.0, 1.0], size=30)
    models = {
        "MTL toy": {
            42: {
                "er": (rng.integers(0, 2, size=30), rng.uniform(0, 1, size=30)),
                "pgr": (rng.integers(0, 2, size=30), rng.uniform(0, 1, size=30)),
                "her2": (rng.integers(0, 2, size=30), rng.uniform(0, 1, size=30)),
                "ki67": (rng.integers(0, 2, size=30), rng.uniform(0, 1, size=30)),
                "grade": (y_grade, p_grade),
            }
        }
    }
    pc_df = compute_per_class_metrics(models)
    assert len(pc_df) == 4 * 2 + 3
    cm_df = compute_grade_confusion_matrices(models)
    assert len(cm_df) == 9
    assert abs(cm_df["count_mean"].sum() - 30.0) < 1e-9

    # Synthetic sweep CSV covering feature-set and _sw ablation slices
    rows = []
    for feat in ("all", "all_sw", "wilcoxon1000", "wilcoxon1000_sw", "pca500", "pca500_sw"):
        for t in ("er", "pgr", "her2", "ki67", "grade"):
            rows.append(
                {
                    "features": feat,
                    "grade_head": "softmax",
                    "pam50": False,
                    "dropout": 0.3,
                    "lr": 0.001,
                    "shared": "(256, 100)" if feat.startswith("all") else "(500, 100)",
                    "seed": 42,
                    "run_name": f"{feat}_softmax_do0.3_lr0.001_seed42",
                    "target": t,
                    "roc_auc": 0.90,
                    "balanced_accuracy": 0.80,
                    "macro_f1": 0.78,
                }
            )
    sweep_path = tmp_path / "sweep.csv"
    pd.DataFrame(rows).to_csv(sweep_path, index=False)
    abl_df = extract_mtl_ablations(sweep_path)
    assert "feature_set_no_sw_softmax_do0.3_lr0.001" in set(abl_df["ablation_group"])
    assert "sw_norm_all_softmax_do0.3_lr0.001" in set(abl_df["ablation_group"])
