"""Multi-task MLP: one shared network with one small output branch per biomarker.

This file only defines building blocks; it does not train anything. It is imported by:
    - modeling/train_mtl.py          builds the model, loss and optimizer, runs the training loop
    - modeling/sweep_mtl.py          loops train_mtl.py over hyperparameters and seeds
    - modeling/held_out_test_mtl.py  turns saved models' outputs into probabilities and metrics

Inputs come from features.py (load_features), labels too (NaN = label not known).

Design, with sources:
    - shared trunk + per-target branches, sizes [500, 100] / [50, 10]: Beebe-Wang 2021 (MD-AD)
    - missing labels masked out of each target's loss: Beebe-Wang 2021 (ignorenans_mse)
    - equal task weights by default: Beebe-Wang 2021; fixed unequal weights: Qiu 2026
    - raw logits out, sigmoid/softmax inside the loss: Zhang 2026 (GEX-nils)
    - pos_weight / focal-loss switch for class imbalance: Zhang 2026 (GEX-nils), Qiu 2026
    - ordinal grade head (CORAL): Cao et al. 2020; motivated by grade being the
      least reproducible label (pathologist kappa 0.58, Brueffer 2018)
    - optional PAM50 head with label smoothing 0.05: Qiu 2026
    - no weight decay on biases: Zhang 2026 (GEX-nils), after Gorishniy et al. 2021

    from breast_cancer_mlp.modeling.mtl import (
        MultiTaskLoss, MultiTaskMLP, encode_labels, imbalance_weights, task_specs)
    tasks = task_specs(grade_head="ordinal", pam50=True)
    model = MultiTaskMLP(n_inputs=500, tasks=tasks)
    logits, embedding = model(x)
"""

# array maths for the labels and probabilities
import numpy as np

# labels arrive from features.load_features as a DataFrame
import pandas as pd

# tensors and automatic gradients
import torch

# neural-network layers
from torch import nn

# loss functions (cross-entropy, BCE) and activations
import torch.nn.functional as F

# The four binary biomarkers, each coded 0/1 by split.py
BINARY_TARGETS = ["er", "pgr", "her2", "ki67"]
# Fixed class order for PAM50 (as coded in split.py), so class index 0..4 always means the same subtype
PAM50_CLASSES = ["Basal", "Her2", "LumA", "LumB", "Normal"]


def task_specs(grade_head: str = "softmax", pam50: bool = False) -> dict[str, tuple[str, int]]:
    """Which output each target gets: {target: (kind, number of output units)}.

    kind is "binary" (1 logit), "softmax" (one logit per class) or "ordinal" (K-1 logits).
    """
    # each binary biomarker gets one logit: the log-odds of being positive
    tasks = {t: ("binary", 1) for t in BINARY_TARGETS}
    # grade 1/2/3: plain 3-class softmax, or ordinal with 2 logits (grade > 1, grade > 2)
    tasks["grade"] = ("ordinal", 2) if grade_head == "ordinal" else ("softmax", 3)
    # optional auxiliary target that shares the trunk (Qiu 2026)
    if pam50:
        # 5 intrinsic subtypes
        tasks["pam50"] = ("softmax", len(PAM50_CLASSES))
    # dict order = output order everywhere else
    return tasks


def encode_labels(y: pd.DataFrame, tasks: dict) -> dict[str, torch.Tensor]:
    """Turn the labels DataFrame into one float tensor per target, keeping NaN for missing.

    Binary targets stay 0/1. Grade becomes class index 0/1/2 (grade - 1). PAM50 becomes its
    index in PAM50_CLASSES. NaN is never replaced: the loss masks it out (see masked_task_loss).
    """
    # one tensor per target
    out = {}
    # only the targets this model predicts
    for t in tasks:
        if t == "grade":
            # grades 1,2,3 -> classes 0,1,2; NaN stays NaN
            values = y[t].astype(float) - 1
        elif t == "pam50":
            # map subtype names to 0..4; unknown or missing names become NaN
            values = y[t].map({c: i for i, c in enumerate(PAM50_CLASSES)}).astype(float)
        else:
            # binary 0/1, NaN where unknown
            values = y[t].astype(float)
        # float so NaN fits
        out[t] = torch.tensor(values.to_numpy(), dtype=torch.float32)
    return out


def imbalance_weights(labels: dict[str, torch.Tensor], tasks: dict) -> tuple[dict, dict]:
    """Class-balancing weights from the TRAINING labels only (Qiu 2026; Zhang 2026's pos_weight).

    Returns (pos_weight, class_weight):
      pos_weight[t]   = negatives / positives for each binary target. Values above 1 up-weight a
                        rare positive class (HER2), values below 1 a rare negative class (ER).
      class_weight[t] = n / (K * count_k) per class for multi-class targets ("balanced", as in
                        scikit-learn), so each class contributes equally to the loss on average.
    """
    # filled per target below
    pos_weight, class_weight = {}, {}
    for t, (kind, n_out) in tasks.items():
        # only known labels count
        y = labels[t][~torch.isnan(labels[t])]
        if kind == "binary":
            # negatives / positives
            pos_weight[t] = (y == 0).sum() / (y == 1).sum()
        else:
            # ordinal has K-1 logits for K classes
            k = n_out + 1 if kind == "ordinal" else n_out
            # tumors per class
            counts = torch.bincount(y.long(), minlength=k).float()
            # rarer class -> larger weight
            class_weight[t] = len(y) / (k * counts)
    return pos_weight, class_weight


def mlp_block(n_in: int, sizes: tuple[int, ...], dropout: float) -> nn.Sequential:
    """Stack of Linear -> ReLU -> Dropout layers, as in each MD-AD layer (Beebe-Wang 2021)."""
    # collected in order, then wrapped in nn.Sequential
    layers = []
    # one fully connected layer per entry, e.g. [500, 100]
    for size in sizes:
        layers += [nn.Linear(n_in, size), nn.ReLU(), nn.Dropout(dropout)]
        # the next layer takes this layer's output
        n_in = size
    return nn.Sequential(*layers)


class OrdinalOutput(nn.Module):
    """CORAL output for ordered classes (Cao et al. 2020).

    One shared weight vector plus K-1 separate biases. Logit k scores P(grade > k+1). Sharing
    the weights keeps the thresholds in order, so P(grade > 1) >= P(grade > 2) always holds.
    """

    def __init__(self, n_in: int, n_thresholds: int):
        # set up nn.Module internals
        super().__init__()
        # one score per tumor, shared by thresholds
        self.score = nn.Linear(n_in, 1, bias=False)
        # one learned cut point per threshold
        self.bias = nn.Parameter(torch.zeros(n_thresholds))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, 1) + (K-1,) -> (batch, K-1) logits
        return self.score(x) + self.bias


class MultiTaskMLP(nn.Module):
    """Shared trunk -> one small branch per target (hard parameter sharing).

    Sizes default to MD-AD's (Beebe-Wang 2021): shared [500, 100], each branch [50, 10].
    For the ~16k-gene input, try a smaller first layer (e.g. [256, 100]): Zhang 2026's MLP
    lost accuracy above 10k genes, and 16k x 500 is ~8M weights for 2.6k training tumors.
    """

    def __init__(
        self,
        # number of input features (500 for pca500, 1000, or ~16k)
        n_inputs: int,
        # from task_specs()
        tasks: dict,
        # trunk layer sizes (Beebe-Wang 2021)
        shared: tuple[int, ...] = (500, 100),
        # per-target branch sizes (Beebe-Wang 2021)
        heads: tuple[int, ...] = (50, 10),
        # MD-AD used 0.1; Qiu 2026 used 0.2-0.4; sweep {0.1, 0.3}
        dropout: float = 0.1,
    ):
        # set up nn.Module internals
        super().__init__()
        # kept so forward() and the loss know each target's output type
        self.tasks = tasks
        # layers every target uses
        self.shared = mlp_block(n_inputs, shared, dropout)
        # one branch per target; ModuleDict registers its weights
        self.heads = nn.ModuleDict()
        for t, (kind, n_out) in tasks.items():
            # final layer outputs raw logits, no activation (Zhang 2026, GEX-nils)
            out = (
                OrdinalOutput(heads[-1], n_out)
                if kind == "ordinal"
                else nn.Linear(heads[-1], n_out)
            )
            self.heads[t] = nn.Sequential(mlp_block(shared[-1], heads, dropout), out)

    def forward(self, x: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Returns ({target: logits}, shared embedding).

        The embedding (last shared layer, 100 units) is returned for interpretation later:
        MD-AD built its consensus embedding and node-level Integrated Gradients from it.
        """
        # shared representation, shape (batch, shared[-1])
        z = self.shared(x)
        # every branch reads z
        return {t: head(z) for t, head in self.heads.items()}, z


def masked_task_loss(
    # "binary", "softmax" or "ordinal" (from task_specs)
    kind: str,
    # this target's model output for the batch
    logits: torch.Tensor,
    # this target's labels for the batch, NaN where unknown
    y: torch.Tensor,
    # binary only, from imbalance_weights
    pos_weight: torch.Tensor | None = None,
    # softmax/ordinal only, from imbalance_weights
    class_weight: torch.Tensor | None = None,
    # softmax only; Qiu 2026 used 0.05 for subtype
    label_smoothing: float = 0.0,
    # binary only; 0 = off, 2 is the usual "on" (Lin et al. 2017)
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Loss for one target over the tumors whose label is known (Beebe-Wang 2021's masking).

    Missing labels are dropped, never filled in, so an unknown Ki67 is not counted as Ki67-low.
    If no tumor in the batch has this label, returns 0 with no gradient: the target is
    skipped for this batch instead of producing NaN (0/0), which would spread through every
    weight in the model. MD-AD's ignorenans_mse lacked this guard.
    """
    # True where the label is known
    known = ~torch.isnan(y)
    # whole batch unlabelled for this target (most likely for Ki67)
    if not known.any():
        # zero loss that stays attached to the graph
        return logits.sum() * 0.0
    # keep labelled tumors only
    logits, y = logits[known], y[known]

    if kind == "binary":
        # (n, 1) -> (n,)
        logits = logits.squeeze(-1)
        # BCE with the sigmoid built in (numerically stable); pos_weight balances the classes
        bce = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=pos_weight, reduction="none"
        )
        # focal loss: shrink the loss of tumors already predicted well
        if focal_gamma > 0:
            # predicted P(positive)
            p = torch.sigmoid(logits)
            # probability given to the true class
            p_true = torch.where(y == 1, p, 1 - p)
            # confident, correct tumors count less
            bce = (1 - p_true) ** focal_gamma * bce
        # average over labelled tumors
        return bce.mean()

    if kind == "softmax":
        # multi-class cross-entropy with softmax built in; class_weight balances the classes
        return F.cross_entropy(
            logits, y.long(), weight=class_weight, label_smoothing=label_smoothing
        )

    # ordinal (CORAL): class c becomes K-1 yes/no answers to "is the class above k?"
    # 0, 1, ... K-2
    thresholds = torch.arange(logits.shape[1], device=y.device)
    # grade 2 (class 1) -> [1, 0]
    above = (y.unsqueeze(1) > thresholds).float()
    # per tumor
    bce = F.binary_cross_entropy_with_logits(logits, above, reduction="none").sum(1)
    # per tumor
    w = class_weight[y.long()] if class_weight is not None else torch.ones_like(y)
    # weighted mean, like cross_entropy's weighting
    return (w * bce).sum() / w.sum()


class MultiTaskLoss(nn.Module):
    """Weighted sum of the masked per-target losses: total = sum_t weight_t * loss_t.

    Task weights default to 1 for every target (Beebe-Wang 2021). If the PAM50 head is on,
    give it e.g. 0.5 so the auxiliary target does not dominate (fixed weights as in Qiu 2026).
    """

    def __init__(
        self,
        # from task_specs()
        tasks: dict,
        # missing targets default to 1.0
        task_weights: dict[str, float] | None = None,
        # from imbalance_weights (training labels)
        pos_weight: dict | None = None,
        # from imbalance_weights (training labels)
        class_weight: dict | None = None,
        # applied to the PAM50 head only
        label_smoothing: float = 0.0,
        # applied to binary heads; 0 = plain weighted BCE
        focal_gamma: float = 0.0,
    ):
        # set up nn.Module internals
        super().__init__()
        # target -> (kind, n_out)
        self.tasks = tasks
        # default 1
        self.task_weights = {t: (task_weights or {}).get(t, 1.0) for t in tasks}
        # empty dict = no balancing
        self.pos_weight = pos_weight or {}
        # empty dict = no balancing
        self.class_weight = class_weight or {}
        # stored for forward()
        self.label_smoothing = label_smoothing
        # stored for forward()
        self.focal_gamma = focal_gamma

    def forward(
        self, logits: dict[str, torch.Tensor], labels: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Returns (total loss to backpropagate, {target: loss value} for logging in train_mtl.py)."""
        # running weighted sum, and each target's loss for the logs
        total, parts = 0.0, {}
        for t, (kind, _) in self.tasks.items():
            # move balancing weights to the model's device (CPU/MPS)
            device = logits[t].device
            # None if not set
            pw, cw = self.pos_weight.get(t), self.class_weight.get(t)
            loss = masked_task_loss(
                kind,
                logits[t],
                labels[t],
                pos_weight=None if pw is None else pw.to(device),
                class_weight=None if cw is None else cw.to(device),
                label_smoothing=self.label_smoothing if t == "pam50" else 0.0,
                focal_gamma=self.focal_gamma,
            )
            # weighted contribution to the total
            total = total + self.task_weights[t] * loss
            # plain number for logging (no gradient)
            parts[t] = loss.item()
        return total, parts


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Optimizer groups for AdamW: weight decay on weight matrices only, not on biases.

    Zhang 2026 (GEX-nils) excluded biases and normalization layers from decay, following
    Gorishniy et al. 2021. AdamW's decay replaces MD-AD's per-layer L2 penalty.
        torch.optim.AdamW(param_groups(model, 1e-4), lr=1e-3)   # in train_mtl.py
    """
    # weight matrices
    decay = [p for p in model.parameters() if p.ndim >= 2]
    # biases and CORAL cut points
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# inference only: no gradients needed
@torch.no_grad()
def to_probabilities(logits: dict[str, torch.Tensor], tasks: dict) -> dict[str, np.ndarray]:
    """Logits -> probabilities, for held_out_test_mtl.py and validation metrics in train_mtl.py.

    binary  -> P(positive), shape (n,)
    softmax -> P(each class), shape (n, K)
    ordinal -> P(each class), shape (n, K): from P(above k), class k = P(>k-1) - P(>k)
    """
    # one array per target
    probs = {}
    for t, (kind, _) in tasks.items():
        # back to CPU float32 for numpy
        z = logits[t].float().cpu()
        if kind == "binary":
            # P(positive)
            probs[t] = torch.sigmoid(z).squeeze(-1).numpy()
        elif kind == "softmax":
            # rows sum to 1
            probs[t] = torch.softmax(z, dim=1).numpy()
        else:
            # P(class > k) for each threshold k
            above = torch.sigmoid(z)
            # P(>-1)=1, P(>K-1)=0
            ones, zeros = torch.ones(len(z), 1), torch.zeros(len(z), 1)
            # [1, P(>0), P(>1), 0]
            cum = torch.cat([ones, above, zeros], dim=1)
            # neighbouring differences = class probs
            probs[t] = (cum[:, :-1] - cum[:, 1:]).numpy()
    return probs
