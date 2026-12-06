"""Train one multi-task MLP (modeling/mtl.py) on one input from features.py.

    make train_mtl                                   # defaults: pca500, seed 42
    uv run python breast_cancer_mlp/modeling/train_mtl.py --features wilcoxon1000_sw \
        --grade-head ordinal --pam50 --dropout 0.3 --seed 43

One call = one configuration and one seed. sweep_mtl.py calls train() in a loop over
configurations and seeds; held_out_test_mtl.py loads the saved models and scores the test set.
The test split is never touched here.

Each epoch the model is scored on the validation split. Training stops once the mean
validation ROC-AUC of the five biomarkers (er, pgr, her2, ki67, grade) has not improved for
`patience` epochs, and the weights from the best epoch are kept. This is the same number
the XGBoost baseline (notebook 1.0) was ranked by, so the two models are compared on the
same footing. PAM50, when on, is an auxiliary target: it is trained and reported, but is
not part of the stopping score.

Outputs (ignored by git, like the rest of models/):
    models/mtl/<run_name>/model.pt          weights from the best epoch + everything needed to rebuild
    models/mtl/<run_name>/history.csv       per-epoch train loss (total and per target), val metrics
    models/mtl/<run_name>/val_metrics.csv   per-target validation metrics at the best epoch

    from breast_cancer_mlp.modeling.train_mtl import TrainConfig, train
    result = train(TrainConfig(features="pca500", grade_head="ordinal", seed=43))
    result["val_score"], result["val_metrics"]
"""

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
import torch
import typer

from breast_cancer_mlp.config import MODELS_DIR, RANDOM_SEED
from breast_cancer_mlp.features import FEATURES_DIR, load_features
from breast_cancer_mlp.modeling.mtl import (
    PAM50_CLASSES,
    MultiTaskLoss,
    MultiTaskMLP,
    encode_labels,
    imbalance_weights,
    param_groups,
    task_specs,
    to_probabilities,
)

# where each run's folder goes
MTL_MODELS_DIR = MODELS_DIR / "mtl"
# the five biomarkers whose mean validation ROC-AUC picks the best epoch (as in notebook 1.0)
SCORED_TARGETS = ["er", "pgr", "her2", "ki67", "grade"]

app = typer.Typer()


@dataclass
class TrainConfig:
    """Everything that defines one run. sweep_mtl.py varies these fields."""

    # input from features.py: all, wilcoxon1000, pca500, each optionally with _sw
    features: str = "pca500"
    # "softmax" (3 classes) or "ordinal" (CORAL, Cao et al. 2020)
    grade_head: str = "softmax"
    # add the PAM50 subtype as an auxiliary target (Qiu 2026)
    pam50: bool = False
    # PAM50 task weight, so the auxiliary target does not dominate (mtl.py: MultiTaskLoss)
    pam50_weight: float = 0.5
    # label smoothing on the PAM50 head (Qiu 2026 used 0.05)
    label_smoothing: float = 0.05
    # trunk and per-target branch sizes (Beebe-Wang 2021, MD-AD)
    shared: tuple[int, ...] = (500, 100)
    heads: tuple[int, ...] = (50, 10)
    dropout: float = 0.1
    # class balancing from training labels: pos_weight (binary) and class weights (multi-class)
    balance: bool = True
    # focal loss on the binary heads; 0 = off, 2 = usual "on" (Lin et al. 2017)
    focal_gamma: float = 0.0
    # AdamW settings (mtl.py: param_groups)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    # early stopping on mean validation ROC-AUC
    max_epochs: int = 300
    patience: int = 20
    seed: int = RANDOM_SEED
    # folder name under models/mtl/; built from the config when left empty
    run_name: str = ""

    def name(self) -> str:
        """Readable run name, e.g. pca500_ordinal_pam50_seed42."""
        if self.run_name:
            return self.run_name
        parts = [self.features, self.grade_head] + (["pam50"] if self.pam50 else [])
        return "_".join(parts + [f"seed{self.seed}"])


def pick_device() -> torch.device:
    """CUDA if present, else Apple-silicon GPU (MPS), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed every random number generator a run uses (weight init, dropout, batch order).

    Runs on CPU repeat exactly. On GPU (CUDA/MPS) some kernels are not deterministic, so
    repeated runs can differ slightly; that is why sweep_mtl.py averages over several seeds.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_biomarkers(
    probs: dict[str, np.ndarray], y: pd.DataFrame, tasks: dict
) -> pd.DataFrame:
    """Per-target metrics on the tumors that have a label for that target.

    Same metrics and definitions as evaluate_biomarkers in notebook 1.0 (XGBoost), so results
    line up: binary ROC-AUC at threshold 0.5 for the class metrics; grade and PAM50 use
    one-vs-rest macro ROC-AUC and argmax for the class metrics.
    """
    rows = []
    for t, (kind, _) in tasks.items():
        # skip tumors with no label for this target
        known = y[t].notna().to_numpy()
        p = probs[t][known]
        if t == "pam50":
            y_true = y.loc[known, t].map({c: i for i, c in enumerate(PAM50_CLASSES)}).to_numpy()
        elif t == "grade":
            # grades 1/2/3 -> classes 0/1/2, matching the model's outputs
            y_true = y.loc[known, t].astype(int).to_numpy() - 1
        else:
            y_true = y.loc[known, t].astype(int).to_numpy()
        if kind == "binary":
            auc = roc_auc_score(y_true, p)
            y_pred = (p >= 0.5).astype(int)
        else:
            auc = roc_auc_score(y_true, p, multi_class="ovr", average="macro")
            y_pred = p.argmax(axis=1)
        rows.append(
            {
                "target": t,
                "n": int(known.sum()),
                "roc_auc": auc,
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro"),
            }
        )
    return pd.DataFrame(rows).set_index("target")


@torch.no_grad()
def predict_logits(model: MultiTaskMLP, X: torch.Tensor, batch_size: int = 1024) -> dict:
    """Model outputs for a whole split, in eval mode (dropout off), batched to bound memory."""
    model.eval()
    chunks = [model(X[i : i + batch_size])[0] for i in range(0, len(X), batch_size)]
    return {t: torch.cat([c[t] for c in chunks]) for t in model.tasks}


def train(
    cfg: TrainConfig,
    features_dir: Path = FEATURES_DIR,
    out_dir: Path = MTL_MODELS_DIR,
    save: bool = True,
) -> dict:
    """Train one model. Returns the best epoch's model, validation score and metrics, and history."""
    data = load_features(cfg.features, features_dir)
    (X_train, y_train), (X_val, y_val) = data["train"], data["val"]
    return train_arrays(cfg, X_train, y_train, X_val, y_val, out_dir, save)


def train_arrays(
    cfg: TrainConfig,
    X_train: np.ndarray,
    y_train: pd.DataFrame,
    X_val: np.ndarray,
    y_val: pd.DataFrame,
    out_dir: Path = MTL_MODELS_DIR,
    save: bool = True,
) -> dict:
    """train() on arrays already in memory, with X_val/y_val used for early stopping.

    survival_analysis_mtl.py calls this directly: its cross-fitting folds build their own
    inputs instead of using the saved features.py files.
    """
    set_seed(cfg.seed)
    device = pick_device()

    tasks = task_specs(grade_head=cfg.grade_head, pam50=cfg.pam50)
    # labels as tensors with NaN for missing; balancing weights from training labels only
    labels_train = encode_labels(y_train, tasks)
    pos_weight, class_weight = imbalance_weights(labels_train, tasks) if cfg.balance else ({}, {})

    model = MultiTaskMLP(
        X_train.shape[1],
        tasks,
        shared=tuple(cfg.shared),
        heads=tuple(cfg.heads),
        dropout=cfg.dropout,
    ).to(device)
    loss_fn = MultiTaskLoss(
        tasks,
        task_weights={"pam50": cfg.pam50_weight},
        pos_weight=pos_weight,
        class_weight=class_weight,
        label_smoothing=cfg.label_smoothing,
        focal_gamma=cfg.focal_gamma,
    )
    optimizer = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr)

    # all splits fit in memory (the ~16k-gene input is ~170 MB for train), so keep them on the device
    X_train_t = torch.from_numpy(X_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    labels_train = {t: v.to(device) for t, v in labels_train.items()}
    # own generator so the batch order depends only on cfg.seed
    gen = torch.Generator().manual_seed(cfg.seed)

    history, best = [], {"score": -np.inf, "epoch": 0, "state": None, "metrics": None}
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        # running per-target loss, weighted by batch size, for the epoch's log row
        sums, n_seen = {}, 0
        for idx in torch.randperm(len(X_train_t), generator=gen).split(cfg.batch_size):
            idx = idx.to(device)
            logits, _ = model(X_train_t[idx])
            total, parts = loss_fn(logits, {t: v[idx] for t, v in labels_train.items()})
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            for k, v in {"total": total.item(), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v * len(idx)
            n_seen += len(idx)

        # score this epoch on validation
        val_probs = to_probabilities(predict_logits(model, X_val_t), tasks)
        val_metrics = evaluate_biomarkers(val_probs, y_val, tasks)
        score = val_metrics.loc[SCORED_TARGETS, "roc_auc"].mean()
        history.append(
            {
                "epoch": epoch,
                **{f"train_loss_{k}": v / n_seen for k, v in sums.items()},
                **{f"val_auc_{t}": a for t, a in val_metrics["roc_auc"].items()},
                "val_mean_auc": score,
            }
        )

        if score > best["score"]:
            # copy, or the stored weights would keep changing with the model
            best = {
                "score": score,
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
                "metrics": val_metrics,
            }
        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"epoch {epoch:>3} | train loss {history[-1]['train_loss_total']:.4f} | val mean AUC {score:.4f}"
            )
        if epoch - best["epoch"] >= cfg.patience:
            logger.info(f"no improvement for {cfg.patience} epochs, stopping at epoch {epoch}")
            break

    model.load_state_dict(best["state"])
    history = pd.DataFrame(history)
    logger.success(
        f"{cfg.name()}: best epoch {best['epoch']}, val mean AUC {best['score']:.4f} ({device})"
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
                "val_score": best["score"],
            },
            run_dir / "model.pt",
        )
        history.to_csv(run_dir / "history.csv", index=False)
        best["metrics"].to_csv(run_dir / "val_metrics.csv")
        logger.info(f"saved to {run_dir}")

    return {
        "model": model,
        "config": cfg,
        "best_epoch": best["epoch"],
        "val_score": best["score"],
        "val_metrics": best["metrics"],
        "history": history,
    }


def load_model(run_dir: Path, device: torch.device | None = None) -> tuple[MultiTaskMLP, dict]:
    """Rebuild a saved model from its model.pt (for held_out_test_mtl.py). Returns (model, checkpoint)."""
    ckpt = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = MultiTaskMLP(
        ckpt["n_inputs"],
        ckpt["tasks"],
        shared=tuple(cfg["shared"]),
        heads=tuple(cfg["heads"]),
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device or pick_device()).eval(), ckpt


def parse_sizes(text: str) -> tuple[int, ...]:
    """ "500,100" -> (500, 100), for the layer-size options on the command line."""
    return tuple(int(s) for s in text.split(",") if s.strip())


@app.command()
def main(
    features: str = TrainConfig.features,
    grade_head: str = TrainConfig.grade_head,
    pam50: bool = TrainConfig.pam50,
    pam50_weight: float = TrainConfig.pam50_weight,
    label_smoothing: float = TrainConfig.label_smoothing,
    shared: str = "500,100",
    heads: str = "50,10",
    dropout: float = TrainConfig.dropout,
    balance: bool = TrainConfig.balance,
    focal_gamma: float = TrainConfig.focal_gamma,
    lr: float = TrainConfig.lr,
    weight_decay: float = TrainConfig.weight_decay,
    batch_size: int = TrainConfig.batch_size,
    max_epochs: int = TrainConfig.max_epochs,
    patience: int = TrainConfig.patience,
    seed: int = TrainConfig.seed,
    run_name: str = TrainConfig.run_name,
    features_dir: Path = FEATURES_DIR,
    out_dir: Path = MTL_MODELS_DIR,
):
    cfg = TrainConfig(
        features=features,
        grade_head=grade_head,
        pam50=pam50,
        pam50_weight=pam50_weight,
        label_smoothing=label_smoothing,
        shared=parse_sizes(shared),
        heads=parse_sizes(heads),
        dropout=dropout,
        balance=balance,
        focal_gamma=focal_gamma,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        run_name=run_name,
    )
    logger.info(f"config: {json.dumps(asdict(cfg))}")
    result = train(cfg, features_dir, out_dir)
    print(result["val_metrics"].round(3).to_string())


if __name__ == "__main__":
    app()
