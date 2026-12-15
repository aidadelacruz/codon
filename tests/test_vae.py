"""Checks for modeling/vae.py and modeling/train_vae.py on small synthetic data.

    uv run pytest tests/test_vae.py

No real data is loaded, so these run on a fresh clone in a few seconds. Training runs on
CPU (pick_device is patched) so that same-seed runs repeat exactly.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from breast_cancer_mlp.modeling import train_vae
from breast_cancer_mlp.modeling.mtl import task_specs
from breast_cancer_mlp.modeling.sweep_mtl import SHARED_FOR_ALL_GENES
from breast_cancer_mlp.modeling.train_vae import VAEConfig, train_arrays
from breast_cancer_mlp.modeling.vae import (
    PROBE_CS,
    VAE,
    fit_probe,
    kl_divergence,
    kl_weight,
    per_feature_r2,
    probe_probabilities,
    reconstruction_loss,
    vae_loss,
)

N_FEATURES = 30


def toy_data(n: int, seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Features with the labels written into them, and some labels missing (as in SCAN-B)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N_FEATURES)).astype(np.float32)
    signal = X[:, 0] + X[:, 1]
    y = pd.DataFrame(
        {
            "er": (signal > -0.5).astype(float),
            "pgr": (signal > 0).astype(float),
            "her2": (X[:, 2] > 1).astype(float),
            "ki67": (X[:, 3] > 0).astype(float),
            "grade": np.digitize(X[:, 4], [-0.5, 0.5]) + 1.0,
            "pam50": "LumA",
        }
    )
    # a third of Ki67 unknown, as in the real validation split
    y.loc[y.sample(frac=0.33, random_state=seed).index, "ki67"] = np.nan
    y.loc[y.sample(frac=0.05, random_state=seed + 1).index, "grade"] = np.nan
    return X, y


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(train_vae, "pick_device", lambda: torch.device("cpu"))


def small_config(**kwargs) -> VAEConfig:
    settings = {
        "features": "toy",
        "latent": 4,
        "hidden": (16, 8),
        "heads": (8, 4),
        "batch_size": 32,
        "max_epochs": 6,
        "warmup": 3,
        "patience": 2,
    }
    return VAEConfig(**{**settings, **kwargs})


# ---------------------------------------------------------------------------------------------
# Model and loss
# ---------------------------------------------------------------------------------------------


def test_shapes_with_and_without_heads():
    torch.manual_seed(0)
    x = torch.randn(5, N_FEATURES)
    recon, mu, logvar, logits = VAE(N_FEATURES, latent=4, hidden=(16, 8))(x)
    assert recon.shape == (5, N_FEATURES)
    assert mu.shape == logvar.shape == (5, 4)
    assert logits == {}  # arm A: no heads

    tasks = task_specs(grade_head="softmax")
    _, _, _, logits = VAE(N_FEATURES, latent=4, hidden=(16, 8), tasks=tasks)(x)
    assert {t: v.shape for t, v in logits.items()} == {
        "er": (5, 1),
        "pgr": (5, 1),
        "her2": (5, 1),
        "ki67": (5, 1),
        "grade": (5, 3),
    }


def test_decoder_mirrors_encoder():
    model = VAE(N_FEATURES, latent=4, hidden=(16, 8))
    enc = [m.out_features for m in model.encoder if isinstance(m, torch.nn.Linear)]
    dec = [m.out_features for m in model.decoder.modules() if isinstance(m, torch.nn.Linear)]
    assert enc == [16, 8]
    assert dec == [8, 16, N_FEATURES]


def test_eval_mode_uses_mu_so_outputs_repeat():
    torch.manual_seed(0)
    model = VAE(N_FEATURES, latent=4, hidden=(16, 8)).eval()
    x = torch.randn(5, N_FEATURES)
    assert torch.equal(model(x)[0], model(x)[0])
    model.train()
    assert not torch.equal(model(x)[0], model(x)[0])  # z is sampled in training


def test_logvar_is_clamped():
    model = VAE(N_FEATURES, latent=4, hidden=(16, 8))
    with torch.no_grad():
        model.logvar.bias.fill_(1e6)
    _, logvar = model.encode(torch.randn(3, N_FEATURES))
    assert logvar.max().item() == 10.0


def test_kl_is_zero_only_at_the_prior():
    zeros = torch.zeros(3, 4)
    assert kl_divergence(zeros, zeros).item() == 0.0
    assert kl_divergence(zeros + 1, zeros).item() > 0
    assert kl_divergence(zeros, zeros + 1).item() > 0


def test_reconstruction_is_half_the_summed_squared_error_per_tumor():
    x = torch.zeros(2, 3)
    recon = torch.tensor([[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]])
    # tumor 1: 0.5 * 3 = 1.5, tumor 2: 0.5 * 4 = 2.0, mean 1.75
    assert reconstruction_loss(recon, x).item() == pytest.approx(1.75)


def test_kl_warmup_is_linear_then_flat():
    assert kl_weight(1, beta=1.0, warmup=50) == pytest.approx(0.02)
    assert kl_weight(25, beta=0.1, warmup=50) == pytest.approx(0.05)
    assert kl_weight(50, beta=1.0, warmup=50) == 1.0
    assert kl_weight(300, beta=1.0, warmup=50) == 1.0
    assert kl_weight(1, beta=1.0, warmup=0) == 1.0


def test_task_loss_counts_only_with_positive_lambda():
    x, recon = torch.zeros(2, 3), torch.ones(2, 3)
    mu, logvar = torch.zeros(2, 4), torch.zeros(2, 4)
    task = torch.tensor(2.0)
    base, _ = vae_loss(recon, x, mu, logvar, beta=1.0)
    arm_a, _ = vae_loss(recon, x, mu, logvar, beta=1.0, task_loss=task, lam=0.0)
    arm_b, parts = vae_loss(
        recon, x, mu, logvar, beta=1.0, task_loss=task, lam=1.0, task_scale=3.0
    )
    assert arm_a.item() == base.item()
    assert arm_b.item() == pytest.approx(base.item() + 1.0 * 3.0 * 2.0)
    assert parts["task"] == 2.0


def test_per_feature_r2():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    assert per_feature_r2(X, X) == pytest.approx(1.0)
    assert per_feature_r2(X, np.broadcast_to(X.mean(0), X.shape)) == pytest.approx(0.0)
    X[:, 3] = 5.0  # constant feature: skipped instead of dividing by zero
    assert np.isfinite(per_feature_r2(X, X))


# ---------------------------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------------------------


def test_probe_handles_missing_labels_and_returns_mtl_shaped_probabilities():
    X_train, y_train = toy_data(400, seed=0)
    X_val, y_val = toy_data(200, seed=1)
    probes = fit_probe(X_train, y_train, X_val, y_val, seed=0)
    assert set(probes) == {"er", "pgr", "her2", "ki67", "grade"}
    assert all(p["C"] in PROBE_CS for p in probes.values())
    # the labels are linear in the features, so a linear probe should find them
    assert probes["er"]["val_auc"] > 0.95
    assert probes["grade"]["val_auc"] > 0.9

    probs = probe_probabilities(probes, X_val)
    assert probs["er"].shape == (200,)
    assert probs["grade"].shape == (200, 3)
    assert np.allclose(probs["grade"].sum(1), 1)


def test_probe_ignores_tumors_with_missing_labels():
    X_train, y_train = toy_data(400, seed=0)
    X_val, y_val = toy_data(200, seed=1)
    a = fit_probe(X_train, y_train, X_val, y_val, seed=0)["ki67"]
    # change the features of tumors whose Ki67 is unknown: the Ki67 probe must not move
    X_moved = X_train.copy()
    X_moved[y_train["ki67"].isna().to_numpy()] = 99.0
    b = fit_probe(X_moved, y_train, X_val, y_val, seed=0)["ki67"]
    lr_a, lr_b = a["model"][-1], b["model"][-1]
    assert a["C"] == b["C"]
    # the scaler differs (it sees every row), so compare predictions on labelled tumors
    known = y_train["ki67"].notna().to_numpy()
    assert lr_a.n_features_in_ == lr_b.n_features_in_
    np.testing.assert_allclose(
        a["model"].predict_proba(X_train[known])[:, 1],
        b["model"].predict_proba(X_train[known])[:, 1],
        atol=1e-6,
    )


# ---------------------------------------------------------------------------------------------
# Config and training loop
# ---------------------------------------------------------------------------------------------


def test_config_defaults_and_validation():
    assert VAEConfig(features="all").hidden == SHARED_FOR_ALL_GENES
    assert VAEConfig(features="var5000").hidden == (500, 100)
    assert VAEConfig(arm="A", lam=1.0).task_weight == 0.0  # arm A never uses labels
    assert VAEConfig(arm="B", lam=1.0).task_weight == 1.0
    assert VAEConfig(arm="Blinear", lam=1.0).task_weight == 1.0
    assert VAEConfig(arm="Blinear").heads == ()
    assert (
        VAEConfig(features="var5000", arm="Blinear", latent=32, beta=0.1, seed=42).name()
        == "var5000_armBlinear_z32_beta0.1_seed42"
    )
    assert (
        VAEConfig(features="var1000", arm="B", latent=64, beta=0.1, seed=43).name()
        == "var1000_armB_z64_beta0.1_seed43"
    )
    with pytest.raises(ValueError):
        VAEConfig(arm="C")


@pytest.mark.parametrize("arm", ["A", "B", "Blinear"])
def test_training_runs_and_keeps_only_full_beta_epochs(cpu, arm):
    X_train, y_train = toy_data(200, seed=0)
    X_val, y_val = toy_data(100, seed=1)
    cfg = small_config(arm=arm)
    result = train_arrays(cfg, X_train, y_train, X_val, y_val, save=False)

    history = result["history"]
    assert result["best_epoch"] >= cfg.warmup
    # patience counts only after warmup, so no run stops before warmup + patience
    assert len(history) >= min(cfg.max_epochs, cfg.warmup + cfg.patience)
    assert history["beta"].iloc[-1] == cfg.beta
    assert ("val_head_mean_auc" in history) == (arm != "A")
    assert set(result["val_metrics"].index) == {"er", "pgr", "her2", "ki67", "grade"}
    assert np.isfinite(result["val_r2"])


def test_patience_does_not_count_during_warmup(cpu):
    """With patience 1 and a 4-epoch warmup, the run must still reach epoch 5."""
    X_train, y_train = toy_data(200, seed=0)
    X_val, y_val = toy_data(100, seed=1)
    cfg = small_config(max_epochs=30, warmup=4, patience=1)
    history = train_arrays(cfg, X_train, y_train, X_val, y_val, save=False)["history"]
    assert len(history) >= cfg.warmup + cfg.patience


def test_too_few_epochs_for_warmup_is_an_error(cpu):
    X_train, y_train = toy_data(100, seed=0)
    X_val, y_val = toy_data(50, seed=1)
    with pytest.raises(RuntimeError, match="warmup"):
        train_arrays(
            small_config(max_epochs=2, warmup=5), X_train, y_train, X_val, y_val, save=False
        )


def test_arm_a_training_never_sees_labels(cpu):
    """Arm A's weights must be identical whether the training labels are real or scrambled."""
    X_train, y_train = toy_data(200, seed=0)
    X_val, y_val = toy_data(100, seed=1)
    scrambled = y_train.sample(frac=1, random_state=0).set_index(y_train.index)
    cfg = small_config(arm="A")
    a = train_arrays(cfg, X_train, y_train, X_val, y_val, save=False)["model"].state_dict()
    b = train_arrays(cfg, X_train, scrambled, X_val, y_val, save=False)["model"].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("arm", ["B", "Blinear"])
def test_supervised_arms_use_labels(cpu, arm):
    """The control for the test above: arm B / Blinear weights do depend on the labels."""
    X_train, y_train = toy_data(200, seed=0)
    X_val, y_val = toy_data(100, seed=1)
    scrambled = y_train.sample(frac=1, random_state=0).set_index(y_train.index)
    cfg = small_config(arm=arm)
    a = train_arrays(cfg, X_train, y_train, X_val, y_val, save=False)["model"].state_dict()
    b = train_arrays(cfg, X_train, scrambled, X_val, y_val, save=False)["model"].state_dict()
    assert not all(torch.equal(a[k], b[k]) for k in a)


def test_linear_heads_are_one_linear_layer_per_target():
    tasks = task_specs(grade_head="softmax", pam50=False)
    model = VAE(N_FEATURES, latent=8, hidden=(16,), tasks=tasks, heads=())
    for t, head in model.heads.items():
        layers = [m for m in head.modules() if isinstance(m, torch.nn.Linear)]
        assert len(layers) == 1
        assert layers[0].in_features == 8
        assert layers[0].out_features == (3 if t == "grade" else 1)
    *_, logits = model.eval()(torch.randn(4, N_FEATURES))
    assert logits["grade"].shape == (4, 3)


@pytest.mark.parametrize("arm", ["B", "Blinear"])
def test_saved_run_reloads_with_the_same_outputs(cpu, tmp_path, arm):
    X_train, y_train = toy_data(200, seed=0)
    X_val, y_val = toy_data(100, seed=1)
    cfg = small_config(arm=arm)
    result = train_arrays(cfg, X_train, y_train, X_val, y_val, out_dir=tmp_path, save=True)
    run_dir = tmp_path / cfg.name()
    assert {p.name for p in run_dir.iterdir()} == {
        "model.pt",
        "probe.joblib",
        "history.csv",
        "val_metrics.csv",
    }
    model, ckpt, probes = train_vae.load_vae(run_dir, device=torch.device("cpu"))
    x = torch.from_numpy(X_val)
    with torch.no_grad():
        assert torch.allclose(model.encode(x)[0], result["model"].eval().encode(x)[0])
    assert ckpt["best_epoch"] == result["best_epoch"]
    assert set(probes) == {"er", "pgr", "her2", "ki67", "grade"}


def test_finalist_configs_survive_a_csv_round_trip(tmp_path):
    """Sweep rows read back from CSV (with empty PCA-control cells) rebuild exact configs."""
    from dataclasses import asdict

    from breast_cancer_mlp.modeling.held_out_test_vae import configs_for

    cfg = VAEConfig(features="var1000", arm="B", latent=64, beta=0.1, seed=43)
    row = {**asdict(cfg), "run_name": cfg.name(), "hidden": str(cfg.hidden),
           "heads": str(cfg.heads), "target": "er"}  # fmt: skip
    control = {"run_name": "var1000_armC_z64", "features": "var1000", "arm": "C", "target": "er"}
    path = tmp_path / "sweep.csv"
    pd.DataFrame([row, control]).to_csv(path, index=False)
    (rebuilt,) = configs_for(pd.read_csv(path), [cfg.name()])
    assert rebuilt == cfg
    assert isinstance(rebuilt.max_epochs, int)


def test_linear_arm_config_survives_a_csv_round_trip(tmp_path):
    from dataclasses import asdict

    from breast_cancer_mlp.modeling.held_out_test_vae import configs_for

    cfg = VAEConfig(features="var5000", arm="Blinear", latent=32, beta=0.1, seed=44)
    row = {**asdict(cfg), "run_name": cfg.name(), "hidden": str(cfg.hidden),
           "heads": str(cfg.heads), "target": "er"}  # fmt: skip
    path = tmp_path / "sweep.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    (rebuilt,) = configs_for(pd.read_csv(path), [cfg.name()])
    assert rebuilt == cfg and rebuilt.heads == ()
