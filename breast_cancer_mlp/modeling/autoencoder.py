"""Denoising autoencoder that compresses each tumor's expression into a short embedding.

Used by notebooks/3.0-mn-embedding-auto-encoder.ipynb.

    from breast_cancer_mlp.modeling.autoencoder import AEConfig, embed, prepare_inputs, train_autoencoder

    train, val, test = load_split()
    inputs = prepare_inputs(train, val, test, n_genes=None)    # z-scored genes, fit on train
    model, history = train_autoencoder(inputs.X["train"], inputs.X["val"], AEConfig())
    Z = embed(model, inputs.X)                                 # {"train": (n, 64), "val": ..., "test": ...}

Experiment grid (each setting x seed is one row in reports/3.0_ae_experiments.csv; runs already
in the file are skipped, so it can be stopped and resumed):

    uv run python -m breast_cancer_mlp.modeling.autoencoder

Settings are compared on validation only: mean linear-probe ROC AUC over the six targets
(how much biology a logistic regression can read off the embedding), plus validation
reconstruction R². The test split is never used here.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import typer

from breast_cancer_mlp.config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, SPLITS, TARGETS
from breast_cancer_mlp.split import column_groups, load_split

EXPERIMENTS_PATH = REPORTS_DIR / "3.0_ae_experiments.csv"
SEEDS = [RANDOM_SEED + i for i in range(3)]  # 42, 43, 44, as in the other notebooks

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)

app = typer.Typer()


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AEConfig:
    """One autoencoder setting. Every field is a knob the experiment grid can vary."""

    n_genes: int | None = None  # None = every gene split.py keeps; N = top N by training variance
    latent_dim: int = 64  # size of the embedding
    hidden_sizes: tuple[int, ...] = (1024, 256)  # encoder widths; the decoder mirrors them
    dropout: float = 0.2  # encoder only
    input_mask: float = 0.2  # share of genes zeroed per tumor during training (denoising)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 300
    warmup_epochs: int = 5
    patience: int = 30  # early stopping on validation reconstruction loss
    grad_clip: float = 5.0

    def key(self) -> str:
        """Exact text id of this setting, used to find runs already in the results file."""
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_key(cls, key: str) -> "AEConfig":
        fields = json.loads(key)
        fields["hidden_sizes"] = tuple(fields["hidden_sizes"])
        return cls(**fields)

    def label(self) -> str:
        """Short readable name for tables and plots."""
        genes = "all" if self.n_genes is None else self.n_genes
        hidden = "-".join(map(str, self.hidden_sizes))
        return (
            f"genes={genes} hidden={hidden} z={self.latent_dim} "
            f"mask={self.input_mask} drop={self.dropout} wd={self.weight_decay:g}"
        )


DEFAULT_CONFIG = AEConfig()  # the first run's settings


def default_grid(base: AEConfig = DEFAULT_CONFIG) -> list[AEConfig]:
    """The settings aimed at the overfitting seen with the first run (24 settings).

    - n_genes: all ~16k genes vs the top 5,000 by variance (fewer weights in the outer layers)
    - hidden_sizes: smaller networks overfit less with ~2,600 training tumors
    - input_mask, weight_decay: stronger regularization
    """
    return [
        replace(base, n_genes=g, hidden_sizes=h, input_mask=m, weight_decay=wd)
        for g, h, m, wd in itertools.product(
            (None, 5000), ((1024, 256), (512, 128), (256,)), (0.2, 0.5), (1e-4, 1e-2)
        )
    ]


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


@dataclass
class Inputs:
    """Model inputs for the three splits, all scaled with training statistics."""

    X: dict[str, np.ndarray]  # split -> tumors x genes, z-scored, float32
    labels: dict[str, pd.DataFrame]  # split -> TARGETS columns, NaN = label missing
    genes: list[str]
    scaler: StandardScaler


def prepare_inputs(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, n_genes: int | None = None
) -> Inputs:
    """Pick genes and z-score them. Both steps learn from training tumors only.

    n_genes=None keeps every gene split.py kept (~16k). Otherwise the n_genes genes with the
    largest variance across training tumors.
    """
    _, _, gene_cols = column_groups(train)
    dfs = dict(zip(SPLITS, (train, val, test)))
    genes = train[gene_cols].var().sort_values(ascending=False).index[:n_genes].tolist()
    scaler = StandardScaler().fit(train[genes])
    X = {s: scaler.transform(df[genes]).astype(np.float32) for s, df in dfs.items()}
    return Inputs(
        X=X, labels={s: df[TARGETS] for s, df in dfs.items()}, genes=genes, scaler=scaler
    )


# ---------------------------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------------------------


def _block(n_in: int, n_out: int, dropout: float = 0.0) -> list[nn.Module]:
    # Linear -> BatchNorm -> ReLU (-> Dropout), like make_trunk() in the 2.0 MLPs
    layers = [nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU()]
    return layers + [nn.Dropout(dropout)] if dropout else layers


class Autoencoder(nn.Module):
    """genes -> hidden layers -> embedding (plain linear) -> mirrored hidden layers -> genes."""

    def __init__(
        self,
        n_genes: int,
        latent_dim: int = 64,
        hidden_sizes: tuple[int, ...] = (1024, 256),
        dropout: float = 0.2,
    ):
        super().__init__()
        enc, width = [], n_genes
        for size in hidden_sizes:
            enc += _block(width, size, dropout)
            width = size
        self.encoder = nn.Sequential(*enc, nn.Linear(width, latent_dim))

        dec, width = [], latent_dim
        for size in reversed(hidden_sizes):
            dec += _block(width, size)
            width = size
        self.decoder = nn.Sequential(*dec, nn.Linear(width, n_genes))

    @classmethod
    def from_config(cls, n_genes: int, config: AEConfig) -> "Autoencoder":
        return cls(n_genes, config.latent_dim, config.hidden_sizes, config.dropout)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_tensor(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


def _lr_lambda(epoch: int, warmup: int, total: int) -> float:
    # Linear warm-up, then cosine decay to 0 (same as the 2.0 MLPs)
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1 + np.cos(np.pi * progress))


def train_autoencoder(
    X_train: np.ndarray,
    X_val: np.ndarray,
    config: AEConfig = DEFAULT_CONFIG,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> tuple[Autoencoder, pd.DataFrame]:
    """Train with early stopping on validation reconstruction loss; restores the best weights.

    Returns the model (with .best_epoch set) and a per-epoch history DataFrame.
    Training loss is measured on masked inputs, so it isn't directly comparable to val loss.
    """
    set_seed(seed)
    model = Autoencoder.from_config(X_train.shape[1], config).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: _lr_lambda(e, config.warmup_epochs, config.max_epochs)
    )
    loader = DataLoader(
        TensorDataset(_to_tensor(X_train)),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,  # BatchNorm needs more than one tumor per batch
    )
    loss_fn = nn.MSELoss()
    X_val_t = _to_tensor(X_val).to(DEVICE)

    best_loss, best_state, best_epoch, wait, history = np.inf, None, 0, 0, []
    for epoch in range(config.max_epochs):
        model.train()
        total = 0.0
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            keep = (torch.rand_like(xb) > config.input_mask).float()
            loss = loss_fn(model(xb * keep), xb)  # rebuild the clean profile from a masked one
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            opt.step()
            total += loss.item() * len(xb)
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), X_val_t).item()
        train_loss = total / (len(loader) * config.batch_size)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if verbose and epoch % 25 == 0:
            logger.info(f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f}")

        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= config.patience:
                break

    model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    return model, pd.DataFrame(history)


@torch.no_grad()
def _run_batched(fn, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    out = [
        fn(_to_tensor(X[i : i + batch_size]).to(DEVICE)).cpu()
        for i in range(0, len(X), batch_size)
    ]
    return torch.cat(out).numpy()


def encode(model: Autoencoder, X: np.ndarray) -> np.ndarray:
    """Embeddings for one matrix of z-scored genes."""
    model.eval()
    return _run_batched(model.encoder, X)


def reconstruct(model: Autoencoder, X: np.ndarray) -> np.ndarray:
    model.eval()
    return _run_batched(model, X)


def embed(model: Autoencoder, X: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Embeddings for every split: {"train": ..., "val": ..., "test": ...}."""
    return {s: encode(model, x) for s, x in X.items()}


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


def r2(X_true: np.ndarray, X_hat: np.ndarray) -> float:
    """Share of gene-level variance rebuilt, relative to the training mean (0 after z-scoring)."""
    return float(1 - ((X_true - X_hat) ** 2).sum() / (X_true**2).sum())


def classification_metrics(
    y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, threshold: float | None = None
) -> dict:
    """ROC AUC plus threshold-based metrics, same set as the 2.0 MLP notebooks.

    Predictions are the most likely class (for binary targets, probability >= 0.5), or for
    binary targets probability >= threshold when one is given.
    - Binary targets ("0"/"1"): precision, recall (= sensitivity) and PR AUC are for the
      positive class "1"; specificity is recall of class "0".
    - Grade and PAM50: precision and recall are macro averages over classes; ROC AUC is
      one-vs-rest macro; PR AUC and specificity are left empty.
    Raw accuracy is reported but misleading on imbalanced targets (about 85% of tumors are
    ER+); prefer balanced accuracy, MCC and kappa.
    """
    y_pred = classes[proba.argmax(axis=1)]
    binary = len(classes) == 2
    if binary and threshold is not None:
        y_pred = np.where(proba[:, 1] >= threshold, classes[1], classes[0])
    if binary:
        pos = classes[1]
        roc = roc_auc_score(y_true == pos, proba[:, 1])
        pr_auc = average_precision_score(y_true == pos, proba[:, 1])
        precision = precision_score(y_true, y_pred, pos_label=pos, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=pos, zero_division=0)
        specificity = recall_score(y_true, y_pred, pos_label=classes[0], zero_division=0)
    else:
        roc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes)
        pr_auc = specificity = np.nan
        precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    return {
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }


def linear_probe(
    Z: dict[str, np.ndarray],
    labels: dict[str, pd.DataFrame],
    eval_splits: tuple[str, ...] = ("val", "test"),
    name: str = "",
    targets: list[str] = TARGETS,
) -> pd.DataFrame:
    """Logistic regression per target, fit on train embeddings, scored on eval_splits.

    Tumors missing a label are skipped for that target. class_weight="balanced" handles
    imbalance. One row per target x split; metrics as in classification_metrics().
    """
    rows = []
    for target in targets:
        has = {s: labels[s][target].notna().to_numpy() for s in ("train", *eval_splits)}
        y = {s: labels[s].loc[has[s], target].astype(str).to_numpy() for s in has}
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")
        ).fit(Z["train"][has["train"]], y["train"])
        for s in eval_splits:
            metrics = classification_metrics(y[s], clf.predict_proba(Z[s][has[s]]), clf.classes_)
            rows.append({"input": name, "target": target, "split": s, "n": int(has[s].sum()),
                         **metrics})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------------------------


def run_experiment(
    inputs: Inputs, config: AEConfig, seed: int = RANDOM_SEED
) -> tuple[dict, Autoencoder, pd.DataFrame]:
    """Train one setting with one seed and score it on validation. Returns (row, model, history)."""
    start = time.time()
    model, history = train_autoencoder(inputs.X["train"], inputs.X["val"], config, seed)
    Z = embed(model, {s: inputs.X[s] for s in ("train", "val")})
    probe = linear_probe(Z, inputs.labels, eval_splits=("val",))

    settings = asdict(config)
    settings["n_genes"] = "all" if config.n_genes is None else config.n_genes
    settings["hidden_sizes"] = "-".join(map(str, config.hidden_sizes))
    row = {
        "label": config.label(),
        **settings,
        "seed": seed,
        "best_epoch": model.best_epoch,
        "epochs": len(history),
        "train_r2": r2(inputs.X["train"], reconstruct(model, inputs.X["train"])),
        "val_r2": r2(inputs.X["val"], reconstruct(model, inputs.X["val"])),
        **{f"auc_{t}": a for t, a in zip(probe["target"], probe["roc_auc"])},
        "mean_auc": probe["roc_auc"].mean(),
        "seconds": round(time.time() - start),
        "config_key": config.key(),
    }
    return row, model, history


def run_grid(
    configs: list[AEConfig],
    seeds: list[int] = (RANDOM_SEED,),
    results_path: Path = EXPERIMENTS_PATH,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    experiment_fn=None,
) -> pd.DataFrame:
    """Run every setting x seed not already in results_path; save after each run.

    Returns all rows in the file, including earlier ones. Pass splits=(train, val, test) to
    reuse an already loaded split. experiment_fn(inputs, config, seed) -> (row, model, history)
    defaults to run_experiment; other models (e.g. supervised_autoencoder) pass their own.
    """
    experiment_fn = experiment_fn or run_experiment
    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    done = set(zip(results["config_key"], results["seed"])) if not results.empty else set()
    todo = [(c, s) for c in configs for s in seeds if (c.key(), s) not in done]
    logger.info(f"{len(configs) * len(seeds) - len(todo)} runs already done, {len(todo)} to run")
    if not todo:
        return results

    splits = splits if splits is not None else load_split()
    inputs_by_genes = {}  # prepare each gene set once
    for i, (config, seed) in enumerate(todo, 1):
        if config.n_genes not in inputs_by_genes:
            inputs_by_genes[config.n_genes] = prepare_inputs(*splits, n_genes=config.n_genes)
        row, _, _ = experiment_fn(inputs_by_genes[config.n_genes], config, seed)
        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(results_path, index=False)
        logger.info(
            f"[{i}/{len(todo)}] {config.label()} seed {seed} | "
            f"val R² {row.get('val_r2', float('nan')):.3f} | "
            f"mean AUC {row['mean_auc']:.3f} | {row['seconds']}s"
        )
    return results


def summarize(results: pd.DataFrame, targets: list[str] = TARGETS) -> pd.DataFrame:
    """One row per setting (mean over seeds), best mean validation AUC first."""
    metrics = ["mean_auc", "val_r2", "train_r2", "best_epoch"] + [f"auc_{t}" for t in targets]
    metrics = [m for m in metrics if m in results.columns]
    grouped = results.groupby("config_key")
    out = grouped[metrics].mean()
    out.insert(0, "label", grouped["label"].first())
    out.insert(1, "seeds", grouped.size())
    out.insert(3, "mean_auc_sd", grouped["mean_auc"].std())
    return out.sort_values("mean_auc", ascending=False).reset_index()


def best_config(
    results: pd.DataFrame, min_seeds: int = len(SEEDS), config_cls: type = AEConfig
) -> AEConfig:
    """Setting with the best mean validation AUC, among those run with min_seeds seeds.

    Falls back to all settings if none has that many seeds yet.
    """
    summary = summarize(results)
    enough = summary[summary["seeds"] >= min_seeds]
    return config_cls.from_key((enough if len(enough) else summary)["config_key"].iloc[0])


# ---------------------------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------------------------


def save_embeddings(
    model: Autoencoder, inputs: Inputs, config: AEConfig, name: str | None = None
) -> Path:
    """Save embeddings in the features.py format, plus the model to embed new tumors later.

    data/processed/features/<name>.npz     load with features.load_features(<name>)
    models/features/<name>.pt              load with load_autoencoder(<name>)
    """
    name = name or f"ae{config.latent_dim}"
    Z = embed(model, inputs.X)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURES_DIR / f"{name}.npz"
    np.savez(
        path,
        **{f"X_{s}": Z[s] for s in SPLITS},
        features=np.array([f"AE{i + 1}" for i in range(config.latent_dim)]),
    )

    # labels.csv is normally written by `make features`; write the same file if it's missing
    labels_path = FEATURES_DIR / "labels.csv"
    if not labels_path.exists():
        labels = pd.concat([inputs.labels[s].assign(split=s) for s in SPLITS])
        labels.to_csv(labels_path, index_label="sample")

    (MODELS_DIR / "features").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(config), "genes": inputs.genes,
         "scaler_mean": inputs.scaler.mean_, "scaler_scale": inputs.scaler.scale_},
        MODELS_DIR / "features" / f"{name}.pt",
    )  # fmt: skip
    logger.success(f"Saved {path}")
    return path


def load_autoencoder(name: str) -> tuple[Autoencoder, dict]:
    """A saved autoencoder plus its checkpoint (genes, scaler mean and scale, config).

    To embed new tumors: z-score df[ckpt["genes"]] with the saved scaler, then encode().
    """
    ckpt = torch.load(MODELS_DIR / "features" / f"{name}.pt", weights_only=False)
    config = AEConfig.from_key(json.dumps(ckpt["config"]))
    model = Autoencoder.from_config(len(ckpt["genes"]), config).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


@app.command()
def main(top: int = 3):
    """Run the default grid with seed 42, then rerun the `top` best settings with seeds 43, 44."""
    splits = load_split()
    results = run_grid(default_grid(), [RANDOM_SEED], splits=splits)
    leaders = [AEConfig.from_key(k) for k in summarize(results)["config_key"].iloc[:top]]
    results = run_grid(leaders, SEEDS, splits=splits)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summarize(results).drop(columns="config_key").head(10).round(3).to_string())
    logger.success(f"Best setting: {best_config(results).label()}")


if __name__ == "__main__":
    app()
