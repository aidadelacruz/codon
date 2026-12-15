"""Train one VAE (modeling/vae.py), or one PCA control, and score it with the linear probe.

    uv run python breast_cancer_mlp/modeling/train_vae.py --features wilcoxon1000 --arm A
    uv run python breast_cancer_mlp/modeling/train_vae.py --features var5000 --arm B \
        --latent 64 --beta 0.1 --seed 43
    uv run python breast_cancer_mlp/modeling/train_vae.py --features pca500 --arm C --latent 32

One call = one setting and one seed. sweep_vae.py calls train() and pca_control() in a loop
over the plan's grid (docs/vae_experiment_plan.md). The test split is never touched here.

Arms:
    A  unsupervised VAE (lam = 0). No heads and no labels during training: early stopping
       uses the validation loss reconstruction + beta * KL at the run's full beta.
    B  semi-supervised VAE (lam = 1). MTL heads on mu supply the task loss; early stopping
       uses their mean validation ROC-AUC over the five biomarkers, as in train_mtl.py.
    Blinear  arm B with linear heads (heads=()): one linear layer per biomarker on mu, as in
       the separate supervised autoencoder (notebook 3.1). Everything else as arm B. Added
       after the test set was scored (plan: Deviations).
    C  PCA control: PCA of the input with `latent` components. No training loop.

Early stopping: beta is warmed up linearly over the first `warmup` epochs. Patience counts
only after warmup ends, and only epochs trained at the full beta can be kept as the best
epoch, so every kept model is a VAE with the beta it is labelled with. With the defaults
every run trains for at least 50 epochs.

After training, every arm is scored the same way: the linear probe (vae.fit_probe) is fit
on the training tumors' mu (arm C: PCA scores), with C chosen on validation, and its
validation probabilities are scored with train_mtl.evaluate_biomarkers.

Optimizer: AdamW, lr 1e-3, weight decay 1e-5 on weight matrices only (mtl.param_groups),
gradient norm clipped at 5. Light decay because the KL term already regularizes the latent
space; decoupled decay (AdamW) keeps its strength independent of the summed loss's size.

Outputs (ignored by git, like the rest of models/):
    models/vae/<run_name>/model.pt          best-epoch weights + everything needed to rebuild
    models/vae/<run_name>/probe.joblib      the fitted probes (one per biomarker)
    models/vae/<run_name>/history.csv       per-epoch train losses and validation scores
    models/vae/<run_name>/val_metrics.csv   per-target validation metrics of the probe

    from breast_cancer_mlp.modeling.train_vae import VAEConfig, train
    result = train(VAEConfig(features="var1000", arm="B", latent=64, beta=0.1, seed=43))
    result["val_metrics"], result["val_r2"]
"""

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch
import typer

from breast_cancer_mlp.config import MODELS_DIR, RANDOM_SEED
from breast_cancer_mlp.features import FEATURES_DIR, load_features
from breast_cancer_mlp.modeling.mtl import (
    MultiTaskLoss,
    encode_labels,
    imbalance_weights,
    param_groups,
    task_specs,
    to_probabilities,
)
from breast_cancer_mlp.modeling.sweep_mtl import SHARED_FOR_ALL_GENES
from breast_cancer_mlp.modeling.train_mtl import (
    SCORED_TARGETS,
    evaluate_biomarkers,
    parse_sizes,
    pick_device,
    set_seed,
)
from breast_cancer_mlp.modeling.vae import (
    VAE,
    encode_mu,
    fit_probe,
    kl_divergence,
    kl_weight,
    per_feature_r2,
    probe_probabilities,
    reconstruct,
    reconstruction_loss,
    vae_loss,
)

VAE_MODELS_DIR = MODELS_DIR / "vae"
# the default MTL trunk, used as the encoder for every input except "all"
DEFAULT_HIDDEN = (500, 100)
# the probe always predicts the five biomarkers; softmax grade, no PAM50
PROBE_TASKS = task_specs(grade_head="softmax", pam50=False)

app = typer.Typer()


# VAE arms (arm C, the PCA control, is pca_control); the supervised ones train heads on mu
VAE_ARMS = ("A", "B", "Blinear")
SUPERVISED_ARMS = ("B", "Blinear")


@dataclass
class VAEConfig:
    """Everything that defines one VAE run. sweep_vae.py varies features, arm, latent, beta, seed."""

    # input from features.py: all, wilcoxon1000, wilcoxon5000, var1000, var5000, pca500
    features: str = "wilcoxon1000"
    # "A" unsupervised, "B" semi-supervised, "Blinear" arm B with linear heads
    # (arm C is pca_control, not a VAE)
    arm: str = "A"
    # latent size; the sweep tries 32 and 64
    latent: int = 32
    # KL weight: 1 = a standard VAE, 0.1 = a looser latent
    beta: float = 1.0
    # encoder funnel; empty = the MTL trunk for this input (smaller for "all")
    hidden: tuple[int, ...] = ()
    # arm B heads: the best MTL setting (softmax grade, dropout 0.3, no PAM50)
    heads: tuple[int, ...] = (50, 10)
    grade_head: str = "softmax"
    dropout: float = 0.3
    # task-loss weight for arm B (arm A always uses 0)
    lam: float = 1.0
    # multiply the task loss by the number of input features (see vae.py)
    task_scale: bool = True
    # AdamW, as in train_mtl.py, with lighter weight decay; gradient norm clipping
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    batch_size: int = 128
    # hard cap; early stopping should end things way before this
    max_epochs: int = 300
    patience: int = 20
    # KL warmup length in epochs
    warmup: int = 50
    seed: int = RANDOM_SEED
    # folder name under models/vae/; built from the config when left empty
    run_name: str = ""

    def __post_init__(self):
        if self.arm not in VAE_ARMS:
            raise ValueError(
                f"arm must be one of {VAE_ARMS} (arm C is pca_control), got {self.arm!r}"
            )
        if self.arm == "Blinear":
            # Blinear = arm B but with just one linear layer per biomarker
            self.heads = ()
        if not self.hidden:
            # the 16k-gene input gets the slimmer (256, 100) trunk from the MTL sweep
            self.hidden = SHARED_FOR_ALL_GENES if self.features == "all" else DEFAULT_HIDDEN
        self.hidden, self.heads = tuple(self.hidden), tuple(self.heads)

    @property
    def task_weight(self) -> float:
        """lam actually used: 0 for arm A, so it never sees a label."""
        return self.lam if self.arm in SUPERVISED_ARMS else 0.0

    def name(self) -> str:
        """Readable run name, e.g. var1000_armB_z64_beta0.1_seed43."""
        if self.run_name:
            return self.run_name
        return f"{self.features}_arm{self.arm}_z{self.latent}_beta{self.beta:g}_seed{self.seed}"


@torch.no_grad()
def validation_loss(model: VAE, X: torch.Tensor, beta: float, batch_size: int = 1024) -> dict:
    """Arm A's stopping score: reconstruction + beta * KL on validation at the full beta.

    Eval mode, so z = mu and the number does not depend on random draws. Averaged per tumor.
    """
    model.eval()
    rec = kl = 0.0
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size]
        recon, mu, logvar, _ = model(xb)
        rec += reconstruction_loss(recon, xb).item() * len(xb)
        kl += kl_divergence(mu, logvar).item() * len(xb)
    rec, kl = rec / len(X), kl / len(X)
    return {"recon": rec, "kl": kl, "loss": rec + beta * kl}


@torch.no_grad()
def head_logits(model: VAE, X: torch.Tensor, batch_size: int = 1024) -> dict:
    """Arm B's head outputs for a whole split, eval mode, batched."""
    model.eval()
    chunks = [model(X[i : i + batch_size])[3] for i in range(0, len(X), batch_size)]
    return {t: torch.cat([c[t] for c in chunks]) for t in model.tasks}


def train(
    cfg: VAEConfig,
    features_dir: Path = FEATURES_DIR,
    out_dir: Path = VAE_MODELS_DIR,
    save: bool = True,
) -> dict:
    """Train one VAE, fit the probe on its mu, and return validation results."""
    data = load_features(cfg.features, features_dir)
    (X_train, y_train), (X_val, y_val) = data["train"], data["val"]
    return train_arrays(cfg, X_train, y_train, X_val, y_val, out_dir, save)


def train_arrays(
    cfg: VAEConfig,
    X_train: np.ndarray,
    y_train: pd.DataFrame,
    X_val: np.ndarray,
    y_val: pd.DataFrame,
    out_dir: Path = VAE_MODELS_DIR,
    save: bool = True,
) -> dict:
    """train() on arrays already in memory."""
    start = time.time()
    set_seed(cfg.seed)
    device = pick_device()
    supervised = cfg.arm in SUPERVISED_ARMS

    # heads only for the supervised arms, and no PAM50 head
    tasks = task_specs(grade_head=cfg.grade_head, pam50=False) if supervised else {}
    model = VAE(
        X_train.shape[1],
        cfg.latent,
        hidden=cfg.hidden,
        tasks=tasks,
        heads=cfg.heads,
        dropout=cfg.dropout,
    ).to(device)
    # AdamW, with weight decay on weight matrices only (not biases)
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr)
    # task loss gets multiplied by the number of genes (see vae.py)
    task_scale = float(X_train.shape[1]) if cfg.task_scale else 1.0

    X_train_t = torch.from_numpy(X_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    if supervised:
        # labels only exist in this run for arm B; balancing weights from training labels
        labels_train = encode_labels(y_train, tasks)
        pos_weight, class_weight = imbalance_weights(labels_train, tasks)
        labels_train = {t: v.to(device) for t, v in labels_train.items()}
        task_loss_fn = MultiTaskLoss(tasks, pos_weight=pos_weight, class_weight=class_weight)
    # own generator so the batch order depends only on cfg.seed
    gen = torch.Generator().manual_seed(cfg.seed)

    history = []
    best = {"score": -np.inf, "epoch": 0, "state": None}
    for epoch in range(1, cfg.max_epochs + 1):
        # KL weight for this epoch, ramps up during warmup
        beta_now = kl_weight(epoch, cfg.beta, cfg.warmup)
        model.train()
        sums, n_seen = {}, 0
        for idx in torch.randperm(len(X_train_t), generator=gen).split(cfg.batch_size):
            idx = idx.to(device)
            xb = X_train_t[idx]
            recon, mu, logvar, logits = model(xb)
            task_loss = None
            if supervised:
                task_loss, _ = task_loss_fn(logits, {t: v[idx] for t, v in labels_train.items()})
            total, parts = vae_loss(
                recon, xb, mu, logvar, beta_now, task_loss, cfg.task_weight, task_scale
            )
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}: {parts}")
            optimizer.zero_grad()
            total.backward()
            # clip gradients so one bad batch can't wreck training
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            for k, v in {"total": total.item(), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v * len(idx)
            n_seen += len(idx)

        # val loss always at the full beta, so epochs are comparable
        val = validation_loss(model, X_val_t, cfg.beta)
        row = {
            "epoch": epoch,
            "beta": beta_now,
            **{f"train_{k}": v / n_seen for k, v in sums.items()},
            "val_recon": val["recon"],
            "val_kl": val["kl"],
            "val_loss": val["loss"],
        }
        # supervised arms stop on head AUC, arm A on the VAE loss
        if supervised:
            head_probs = to_probabilities(head_logits(model, X_val_t), tasks)
            head_metrics = evaluate_biomarkers(head_probs, y_val, tasks)
            row["val_head_mean_auc"] = head_metrics.loc[SCORED_TARGETS, "roc_auc"].mean()
            score = row["val_head_mean_auc"]
        else:
            # higher is better everywhere below
            score = -val["loss"]
        history.append(row)

        # only epochs at the full beta can be kept (see module docstring)
        if epoch >= cfg.warmup and score > best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        if epoch % 10 == 0 or epoch == 1:
            msg = f"epoch {epoch:>3} | beta {beta_now:.3f} | val recon {val['recon']:.1f} | val KL {val['kl']:.1f}"
            if supervised:
                msg += f" | val head AUC {row['val_head_mean_auc']:.4f}"
            logger.info(msg)
        # patience counts only after warmup ends
        if epoch >= cfg.warmup and epoch - max(best["epoch"], cfg.warmup) >= cfg.patience:
            logger.info(f"no improvement for {cfg.patience} epochs, stopping at epoch {epoch}")
            break

    if best["state"] is None:
        raise RuntimeError(
            f"max_epochs ({cfg.max_epochs}) ended before warmup ({cfg.warmup}): no epoch at full beta"
        )
    model.load_state_dict(best["state"])
    history = pd.DataFrame(history)

    # score with the probe on mu, the same way for every arm
    Z_train, Z_val = encode_mu(model, X_train_t), encode_mu(model, X_val_t)
    probes = fit_probe(Z_train, y_train, Z_val, y_val, seed=cfg.seed)
    val_metrics = evaluate_biomarkers(probe_probabilities(probes, Z_val), y_val, PROBE_TASKS)
    val_metrics["probe_C"] = pd.Series({t: p["C"] for t, p in probes.items()})
    # also check how well it reconstructs each gene
    val_r2 = per_feature_r2(X_val, reconstruct(model, X_val_t))
    val_score = val_metrics.loc[SCORED_TARGETS, "roc_auc"].mean()
    elapsed = time.time() - start
    logger.success(
        f"{cfg.name()}: best epoch {best['epoch']}, probe val mean AUC {val_score:.4f}, "
        f"val R2 {val_r2:.3f} ({device}, {elapsed:.0f}s)"
    )

    if save:
        run_dir = out_dir / cfg.name()
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in best["state"].items()},
                "config": asdict(cfg),
                "tasks": tasks,
                "n_inputs": X_train.shape[1],
                "best_epoch": best["epoch"],
                "stop_score": best["score"],
            },
            run_dir / "model.pt",
        )
        joblib.dump({t: p["model"] for t, p in probes.items()}, run_dir / "probe.joblib")
        history.to_csv(run_dir / "history.csv", index=False)
        val_metrics.to_csv(run_dir / "val_metrics.csv")
        logger.info(f"saved to {run_dir}")

    return {
        "model": model,
        "probes": probes,
        "config": cfg,
        "best_epoch": best["epoch"],
        "stop_score": best["score"],
        "val_score": val_score,
        "val_metrics": val_metrics,
        "val_r2": val_r2,
        "history": history,
        "elapsed_s": elapsed,
        "device": str(device),
    }


def pca_control(features: str, latent: int, features_dir: Path = FEATURES_DIR) -> dict:
    """Arm C: PCA of the input with `latent` components, scored with the same probe.

    PCA is fit on training tumors only. For pca500 this gives its first `latent` components
    (PCA axes are nested). Deterministic, so it is run once per input and latent size.
    """
    start = time.time()
    data = load_features(features, features_dir)
    (X_train, y_train), (X_val, y_val) = data["train"], data["val"]
    # fit PCA on training tumors only, no peeking at val
    pca = PCA(latent, random_state=RANDOM_SEED).fit(X_train)
    Z_train, Z_val = pca.transform(X_train), pca.transform(X_val)
    probes = fit_probe(Z_train, y_train, Z_val, y_val, seed=RANDOM_SEED)
    val_metrics = evaluate_biomarkers(probe_probabilities(probes, Z_val), y_val, PROBE_TASKS)
    val_metrics["probe_C"] = pd.Series({t: p["C"] for t, p in probes.items()})
    val_r2 = per_feature_r2(X_val, pca.inverse_transform(Z_val))
    val_score = val_metrics.loc[SCORED_TARGETS, "roc_auc"].mean()
    logger.success(
        f"{features}_armC_z{latent}: probe val mean AUC {val_score:.4f}, val R2 {val_r2:.3f}"
    )
    return {
        "pca": pca,
        "probes": probes,
        "val_score": val_score,
        "val_metrics": val_metrics,
        "val_r2": val_r2,
        "elapsed_s": time.time() - start,
    }


def load_vae(run_dir: Path, device: torch.device | None = None) -> tuple[VAE, dict, dict]:
    """Rebuild a saved VAE and its probes. Returns (model, checkpoint, {target: probe})."""
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = VAE(
        ckpt["n_inputs"],
        cfg["latent"],
        hidden=tuple(cfg["hidden"]),
        tasks=ckpt["tasks"],
        heads=tuple(cfg["heads"]),
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    probes = joblib.load(run_dir / "probe.joblib")
    return model.to(device or pick_device()).eval(), ckpt, probes


@app.command()
def main(
    features: str = VAEConfig.features,
    arm: str = VAEConfig.arm,
    latent: int = VAEConfig.latent,
    beta: float = VAEConfig.beta,
    hidden: str = "",
    lam: float = VAEConfig.lam,
    task_scale: bool = VAEConfig.task_scale,
    lr: float = VAEConfig.lr,
    weight_decay: float = VAEConfig.weight_decay,
    batch_size: int = VAEConfig.batch_size,
    max_epochs: int = VAEConfig.max_epochs,
    patience: int = VAEConfig.patience,
    warmup: int = VAEConfig.warmup,
    seed: int = VAEConfig.seed,
    run_name: str = VAEConfig.run_name,
    features_dir: Path = FEATURES_DIR,
    out_dir: Path = VAE_MODELS_DIR,
):
    if arm == "C":
        result = pca_control(features, latent, features_dir)
    else:
        cfg = VAEConfig(
            features=features,
            arm=arm,
            latent=latent,
            beta=beta,
            hidden=parse_sizes(hidden),
            lam=lam,
            task_scale=task_scale,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            warmup=warmup,
            seed=seed,
            run_name=run_name,
        )
        logger.info(f"config: {json.dumps(asdict(cfg))}")
        result = train(cfg, features_dir, out_dir)
    print(result["val_metrics"].round(3).to_string())
    print(f"val R2: {result['val_r2']:.3f}")


if __name__ == "__main__":
    app()
