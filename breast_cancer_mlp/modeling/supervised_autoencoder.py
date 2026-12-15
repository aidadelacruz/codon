"""Supervised autoencoder: an embedding trained to predict the five biomarkers.

Used by notebooks/3.1-mn-embedding-supervised-ae.ipynb. Same encoder and decoder as
autoencoder.py, plus one prediction head per biomarker on the embedding:

    genes ──encoder──▶ z (64) ──┬──▶ decoder ──▶ genes            (reconstruction, weight rec_weight)
                                ├──▶ ER, PgR, HER2, Ki67 heads ──▶ logit each     (masked BCE)
                                └──▶ grade head ──▶ 3 logits (G1/G2/G3)            (masked CE)

- The heads are single linear layers, so the biomarkers must be readable from z with a
  straight line: the same thing the linear probe in notebook 3.0 measured.
- Missing labels are masked out of the loss per target (a tumor without Ki67 still trains
  the other four heads), as in the multi-task XGBoost and MLP.
- Class imbalance: pos_weight = n_neg / n_pos for the binary heads, balanced class weights
  for grade (all from training labels), as in the 2.0 single-task MLPs.
- rec_weight=0 drops the decoder: a plain multi-task MLP with a 64-unit bottleneck.
  rec_weight>0 keeps reconstruction as a regularizer, so z also has to describe the
  whole expression profile, not only the five labels.
- Early stopping watches the validation biomarker loss (mean of the five heads).

PAM50 is not a target here (notebook 3.0 covered it).

    from breast_cancer_mlp.modeling.supervised_autoencoder import SAEConfig, train_sae, predict
"""

import copy
from dataclasses import asdict, dataclass, replace
import itertools
import json
from pathlib import Path
import time

from loguru import logger
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from breast_cancer_mlp.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, SPLITS
from breast_cancer_mlp.modeling.autoencoder import (
    DEVICE,
    Autoencoder,
    Inputs,
    _lr_lambda,
    _to_tensor,
    classification_metrics,
    r2,
    set_seed,
)

BINARY_TARGETS = ["er", "pgr", "her2", "ki67"]
GRADE_CLASSES = [1, 2, 3]
BIOMARKERS = BINARY_TARGETS + ["grade"]
EXPERIMENTS_PATH = REPORTS_DIR / "3.1_sae_experiments.csv"


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SAEConfig:
    """One setting. Defaults start from the best unsupervised autoencoder in notebook 3.0."""

    n_genes: int | None = 5000  # None = every gene split.py keeps
    latent_dim: int = 64
    hidden_sizes: tuple[int, ...] = (256,)
    dropout: float = 0.0  # encoder only
    input_mask: float = 0.2  # share of genes zeroed per tumor during training
    rec_weight: float = 1.0  # 0 = no reconstruction (multi-task MLP with a bottleneck)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 300
    warmup_epochs: int = 5
    patience: int = 30  # early stopping patience (epochs)
    grad_clip: float = 5.0
    stop_on: str = "loss"  # "loss" = validation biomarker loss, "auc" = validation mean head AUC
    init_from: str | None = None  # e.g. "ae64": start the encoder/decoder from a saved 3.0 model

    def key(self) -> str:
        # The two newest fields are left out at their defaults, so runs saved before they
        # existed keep the same key (and are not rerun).
        fields = asdict(self)
        for name, default in (("stop_on", "loss"), ("init_from", None)):
            if fields[name] == default:
                fields.pop(name)
        return json.dumps(fields, sort_keys=True)

    @classmethod
    def from_key(cls, key: str) -> "SAEConfig":
        fields = json.loads(key)
        fields["hidden_sizes"] = tuple(fields["hidden_sizes"])
        return cls(**fields)

    def label(self) -> str:
        genes = "all" if self.n_genes is None else self.n_genes
        hidden = "-".join(map(str, self.hidden_sizes))
        text = (
            f"rec={self.rec_weight:g} genes={genes} hidden={hidden} z={self.latent_dim} "
            f"drop={self.dropout} mask={self.input_mask}"
        )
        if self.lr != 1e-3:
            text += f" lr={self.lr:g}"
        if self.stop_on != "loss":
            text += f" stop={self.stop_on}"
        if self.init_from:
            text += f" init={self.init_from}"
        return text


DEFAULT_CONFIG = SAEConfig()


def default_grid(base: SAEConfig = DEFAULT_CONFIG) -> list[SAEConfig]:
    """24 settings.

    - rec_weight 0 / 0.1 / 1: does keeping reconstruction help the biomarker heads?
    - latent_dim 16 / 64: how small can the embedding be once it is trained for the labels?
    - hidden_sizes (256,) / (512, 128): network size
    - dropout 0 / 0.3: supervised training overfits faster than reconstruction did
    """
    return [
        replace(base, rec_weight=w, latent_dim=d, hidden_sizes=h, dropout=p)
        for w, d, h, p in itertools.product(
            (0.0, 0.1, 1.0), (16, 64), ((256,), (512, 128)), (0.0, 0.3)
        )
    ]


# ---------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------


def encode_targets(labels: pd.DataFrame) -> np.ndarray:
    """tumors x 5 float array: ER/PgR/HER2/Ki67 as 0/1, grade as class index 0/1/2, NaN = missing."""
    Y = np.full((len(labels), len(BIOMARKERS)), np.nan, dtype=np.float32)
    for j, t in enumerate(BINARY_TARGETS):
        Y[:, j] = labels[t].astype("Float64").to_numpy(dtype=np.float32, na_value=np.nan)
    grade = labels["grade"].astype("Float64").to_numpy(dtype=np.float32, na_value=np.nan)
    Y[:, -1] = grade - 1  # 1/2/3 -> 0/1/2
    return Y


def class_weights(Y_train: np.ndarray) -> dict[str, torch.Tensor]:
    """pos_weight (n_neg / n_pos) per binary head, balanced class weights for grade."""
    weights = {}
    for j, t in enumerate(BINARY_TARGETS):
        y = Y_train[~np.isnan(Y_train[:, j]), j]
        weights[t] = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)
    g = Y_train[~np.isnan(Y_train[:, -1]), -1].astype(int)
    counts = np.bincount(g, minlength=len(GRADE_CLASSES))
    weights["grade"] = torch.tensor(len(g) / (len(counts) * counts), dtype=torch.float32)
    return {t: w.to(DEVICE) for t, w in weights.items()}


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


class SupervisedAutoencoder(nn.Module):
    """Autoencoder from autoencoder.py plus a linear head per biomarker on the embedding."""

    def __init__(self, n_genes: int, config: SAEConfig):
        super().__init__()
        self.ae = Autoencoder(n_genes, config.latent_dim, config.hidden_sizes, config.dropout)
        self.heads = nn.ModuleDict(
            {t: nn.Linear(config.latent_dim, 1) for t in BINARY_TARGETS}
            | {"grade": nn.Linear(config.latent_dim, len(GRADE_CLASSES))}
        )
        self.use_decoder = config.rec_weight > 0

    @property
    def encoder(self) -> nn.Module:
        # so autoencoder.encode() / embed() work on this model too
        return self.ae.encoder

    def forward(self, x):
        z = self.ae.encoder(x)
        rebuilt = self.ae.decoder(z) if self.use_decoder else None
        logits = {t: head(z) for t, head in self.heads.items()}
        return z, rebuilt, logits


def biomarker_losses(
    logits: dict[str, torch.Tensor], Y: torch.Tensor, weights: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """One loss per biomarker over the tumors that have that label (others are masked out)."""
    losses = {}
    for j, t in enumerate(BINARY_TARGETS):
        has = ~torch.isnan(Y[:, j])
        if has.any():
            losses[t] = F.binary_cross_entropy_with_logits(
                logits[t][has].squeeze(-1), Y[has, j], pos_weight=weights[t]
            )
    has = ~torch.isnan(Y[:, -1])
    if has.any():
        losses["grade"] = F.cross_entropy(
            logits["grade"][has], Y[has, -1].long(), weight=weights["grade"]
        )
    return losses


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------


def load_pretrained(
    model: SupervisedAutoencoder, name: str, genes: list[str] | None = None
) -> None:
    """Copy a saved 3.0 autoencoder's weights (models/features/<name>.pt) into model.ae.

    The architecture (genes, hidden sizes, embedding size) must match. Weights are copied in
    order, so a different dropout setting (which only shifts layer numbering) is fine.
    """
    ckpt = torch.load(MODELS_DIR / "features" / f"{name}.pt", weights_only=False)
    if genes is not None and list(ckpt["genes"]) != list(genes):
        raise ValueError(f"{name}.pt was trained on different genes than these inputs")
    source = Autoencoder(
        len(ckpt["genes"]),
        ckpt["config"]["latent_dim"],
        tuple(ckpt["config"]["hidden_sizes"]),
        ckpt["config"]["dropout"],
    )
    source.load_state_dict(ckpt["state_dict"])
    src, dst = list(source.state_dict().values()), model.ae.state_dict()
    if len(src) != len(dst) or any(a.shape != b.shape for a, b in zip(src, dst.values())):
        raise ValueError(f"{name}.pt has a different architecture than this model")
    model.ae.load_state_dict(dict(zip(dst.keys(), src)))


def train_sae(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    config: SAEConfig = DEFAULT_CONFIG,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
    genes: list[str] | None = None,
) -> tuple[SupervisedAutoencoder, pd.DataFrame]:
    """Train with early stopping; restores the best weights.

    loss = mean of the five biomarker losses + rec_weight x reconstruction MSE.
    Early stopping follows config.stop_on: the validation biomarker loss (lower is better) or
    the validation mean head ROC AUC (higher is better). With config.init_from, the
    encoder/decoder start from that saved 3.0 autoencoder (pass genes to check they match).
    History has per-epoch train/val losses and validation ROC AUC per biomarker.
    """
    set_seed(seed)
    model = SupervisedAutoencoder(X_train.shape[1], config).to(DEVICE)
    if config.init_from:
        load_pretrained(model, config.init_from, genes)
    weights = class_weights(Y_train)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: _lr_lambda(e, config.warmup_epochs, config.max_epochs)
    )
    loader = DataLoader(
        TensorDataset(_to_tensor(X_train), _to_tensor(Y_train)),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,  # BatchNorm needs more than one tumor per batch
    )
    X_val_t, Y_val_t = _to_tensor(X_val).to(DEVICE), _to_tensor(Y_val).to(DEVICE)

    # score to minimize: val loss, or minus val mean AUC
    best_score, best_state, best_epoch, wait, history = np.inf, None, 0, 0, []
    for epoch in range(config.max_epochs):
        model.train()
        sums = {"train_task": 0.0, "train_rec": 0.0}
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            keep = (torch.rand_like(xb) > config.input_mask).float()
            _, rebuilt, logits = model(xb * keep)
            task = torch.stack(list(biomarker_losses(logits, yb, weights).values())).mean()
            loss = task
            if model.use_decoder:
                rec = F.mse_loss(rebuilt, xb)  # rebuild the clean profile
                loss = loss + config.rec_weight * rec
                sums["train_rec"] += rec.item()
            sums["train_task"] += task.item()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            _, rebuilt, logits = model(X_val_t)
            val_losses = biomarker_losses(logits, Y_val_t, weights)
            val_task = torch.stack(list(val_losses.values())).mean().item()
            val_rec = F.mse_loss(rebuilt, X_val_t).item() if model.use_decoder else np.nan
        row = {"epoch": epoch, **{k: v / len(loader) for k, v in sums.items()},
               "val_task": val_task, "val_rec": val_rec}  # fmt: skip
        row.update({f"val_auc_{t}": a for t, a in head_aucs(logits, Y_val).items()})
        row["val_mean_auc"] = np.mean([row[f"val_auc_{t}"] for t in BIOMARKERS])
        history.append(row)
        if verbose and epoch % 10 == 0:
            logger.info(
                f"epoch {epoch:3d} | train task {row['train_task']:.3f} | val task {val_task:.3f} "
                f"| val mean AUC {row['val_mean_auc']:.4f}"
            )

        score = val_task if config.stop_on == "loss" else -row["val_mean_auc"]
        if score < best_score - 1e-5:
            best_score, best_epoch, wait = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= config.patience:
                break

    model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    return model, pd.DataFrame(history)


# ---------------------------------------------------------------------------------------------
# Prediction and evaluation
# ---------------------------------------------------------------------------------------------


def _probabilities(logits: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """Binary heads -> (n, 2) [P(0), P(1)]; grade -> (n, 3), same layout as predict_proba."""
    out = {}
    for t in BINARY_TARGETS:
        p = torch.sigmoid(logits[t].squeeze(-1)).cpu().numpy()
        out[t] = np.column_stack([1 - p, p])
    out["grade"] = torch.softmax(logits["grade"], dim=1).cpu().numpy()
    return out


def head_aucs(logits: dict[str, torch.Tensor], Y: np.ndarray) -> dict[str, float]:
    """Validation ROC AUC per head (used for the learning curves)."""
    from sklearn.metrics import roc_auc_score

    proba, aucs = _probabilities(logits), {}
    for j, t in enumerate(BIOMARKERS):
        has = ~np.isnan(Y[:, j])
        y = Y[has, j].astype(int)
        p = proba[t][has]
        aucs[t] = (
            roc_auc_score(y, p[:, 1])
            if t != "grade"
            else roc_auc_score(y, p, multi_class="ovr", average="macro")
        )
    return aucs


@torch.no_grad()
def predict(model: SupervisedAutoencoder, X: np.ndarray) -> dict[str, np.ndarray]:
    """Head probabilities for one matrix of z-scored genes."""
    model.eval()
    _, _, logits = model(_to_tensor(X).to(DEVICE))
    return _probabilities(logits)


@torch.no_grad()
def reconstruct(model: SupervisedAutoencoder, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model.ae(_to_tensor(X).to(DEVICE)).cpu().numpy()


def evaluate_heads(
    model: SupervisedAutoencoder,
    inputs: Inputs,
    eval_splits: tuple[str, ...] = ("val", "test"),
    name: str = "",
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Full metric set (classification_metrics) for each head, one row per target x split.

    thresholds: optional cutoff per binary head (from tune_thresholds); default 0.5.
    """
    thresholds = thresholds or {}
    classes = {t: np.array(["0", "1"]) for t in BINARY_TARGETS}
    classes["grade"] = np.array([str(g) for g in GRADE_CLASSES])
    rows = []
    for s in eval_splits:
        proba = predict(model, inputs.X[s])
        for t in BIOMARKERS:
            has = inputs.labels[s][t].notna().to_numpy()
            y = inputs.labels[s].loc[has, t].astype(str).to_numpy()
            metrics = classification_metrics(
                y, proba[t][has], classes[t], threshold=thresholds.get(t)
            )
            rows.append({"input": name, "target": t, "split": s, "n": int(has.sum()), **metrics})
    return pd.DataFrame(rows)


def tune_thresholds(
    model: SupervisedAutoencoder, inputs: Inputs, split: str = "val"
) -> dict[str, float]:
    """Cutoff per binary head that maximizes MCC on `split` (validation; never test)."""
    from sklearn.metrics import matthews_corrcoef

    proba, cutoffs = predict(model, inputs.X[split]), {}
    grid = np.linspace(0.05, 0.95, 91)
    for t in BINARY_TARGETS:
        has = inputs.labels[split][t].notna().to_numpy()
        y = inputs.labels[split].loc[has, t].astype(int).to_numpy()
        p = proba[t][has, 1]
        mcc = [matthews_corrcoef(y, (p >= c).astype(int)) for c in grid]
        cutoffs[t] = float(grid[int(np.argmax(mcc))])
    return cutoffs


# ---------------------------------------------------------------------------------------------
# Experiments (grid machinery is shared with autoencoder.py)
# ---------------------------------------------------------------------------------------------


def run_experiment(
    inputs: Inputs, config: SAEConfig, seed: int = RANDOM_SEED
) -> tuple[dict, SupervisedAutoencoder, pd.DataFrame]:
    """Train one setting with one seed and score the heads on validation."""
    start = time.time()
    Y = {s: encode_targets(inputs.labels[s]) for s in ("train", "val")}
    model, history = train_sae(
        inputs.X["train"], Y["train"], inputs.X["val"], Y["val"], config, seed,
        genes=inputs.genes,
    )  # fmt: skip
    heads = evaluate_heads(model, inputs, eval_splits=("val",))

    settings = asdict(config)
    settings["n_genes"] = "all" if config.n_genes is None else config.n_genes
    settings["hidden_sizes"] = "-".join(map(str, config.hidden_sizes))
    row = {
        "label": config.label(),
        **settings,
        "seed": seed,
        "best_epoch": model.best_epoch,
        "epochs": len(history),
        **{f"auc_{t}": a for t, a in zip(heads["target"], heads["roc_auc"])},
        "mean_auc": heads["roc_auc"].mean(),
        "val_mcc": heads["mcc"].mean(),
        "seconds": round(time.time() - start),
        "config_key": config.key(),
    }
    if model.use_decoder:  # reconstruction is only meaningful when the decoder was trained
        row["train_r2"] = r2(inputs.X["train"], reconstruct(model, inputs.X["train"]))
        row["val_r2"] = r2(inputs.X["val"], reconstruct(model, inputs.X["val"]))
    return row, model, history


# ---------------------------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------------------------


def save_sae(
    model: SupervisedAutoencoder, inputs: Inputs, config: SAEConfig, name: str = "sae64"
) -> Path:
    """Embeddings in the features.py format, plus the model (heads included).

    data/processed/features/<name>.npz     load with features.load_features(<name>)
    models/features/<name>.pt              state_dict, config, genes, scaler
    """
    from breast_cancer_mlp.modeling.autoencoder import embed

    Z = embed(model, inputs.X)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURES_DIR / f"{name}.npz"
    np.savez(
        path,
        **{f"X_{s}": Z[s] for s in SPLITS},
        features=np.array([f"SAE{i + 1}" for i in range(config.latent_dim)]),
    )
    labels_path = FEATURES_DIR / "labels.csv"
    if not labels_path.exists():
        pd.concat([inputs.labels[s].assign(split=s) for s in SPLITS]).to_csv(
            labels_path, index_label="sample"
        )
    (MODELS_DIR / "features").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(config), "genes": inputs.genes,
         "scaler_mean": inputs.scaler.mean_, "scaler_scale": inputs.scaler.scale_},
        MODELS_DIR / "features" / f"{name}.pt",
    )  # fmt: skip
    logger.success(f"Saved {path}")
    return path
