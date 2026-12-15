"""Variational autoencoder (VAE) building blocks for docs/vae_experiment_plan.md.

This file only defines building blocks; it does not train anything. It is imported by:
    - modeling/train_vae.py   builds the model and loss, runs the training loop, fits the probe
    - modeling/sweep_vae.py   loops train_vae.py over the plan's grid and seeds

Design (see the plan for the reasons):
    - encoder: the MTL trunk funnel for the input (mtl.mlp_block), then two linear layers
      for the latent mean mu and log-variance
    - decoder: mirrors the encoder; Gaussian likelihood with unit variance on the input
      features, i.e. 0.5 * squared error summed over features
    - loss: reconstruction + beta * KL + lam * task loss. With beta = 1 and lam = 0 this is
      the negative ELBO (up to a constant). beta is warmed up linearly (kl_weight).
    - arms B / Blinear only: heads read mu, trained with mtl.MultiTaskLoss. Arm B uses the MTL
      heads (mtl.py, 50 -> 10 hidden units); arm Blinear uses heads=(), one linear layer per
      biomarker, as in the separate supervised autoencoder (notebook 3.1). The task
      loss is multiplied by the number of input features (task_scale) so that, relative to
      the summed reconstruction, supervision has the same weight on 1,000 genes as on 16,056.
    - every arm is scored by the same probe (fit_probe): one L2 logistic regression per
      biomarker on mu (arms A, B) or on PCA of the input (arm C)

    from breast_cancer_mlp.modeling.vae import VAE, vae_loss, fit_probe
    model = VAE(n_inputs=1000, latent=32)
    recon, mu, logvar, logits = model(x)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from breast_cancer_mlp.modeling.mtl import OrdinalOutput, mlp_block

# the five biomarkers the probe predicts and the plan scores (PAM50 is not a target)
PROBE_TARGETS = ["er", "pgr", "her2", "ki67", "grade"]
# probe regularization strengths, chosen per target on validation ROC-AUC (plan: Model)
PROBE_CS = (0.01, 0.1, 1.0, 10.0)
# log-variance is clamped to this range so exp(logvar) cannot overflow early in training
LOGVAR_RANGE = (-10.0, 10.0)


class VAE(nn.Module):
    """Encoder -> (mu, logvar) -> sampled z -> decoder, plus optional heads on mu.

    hidden is the encoder funnel, e.g. (500, 100); the decoder uses it in reverse. Dropout
    is applied in the encoder and heads only: dropout in the decoder would add noise to the
    reconstruction the KL term is weighed against.
    """

    def __init__(
        self,
        n_inputs: int,
        latent: int,
        hidden: tuple[int, ...] = (500, 100),
        tasks: dict | None = None,
        heads: tuple[int, ...] = (50, 10),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.tasks = tasks or {}
        # reuse the MTL trunk as the encoder so VAE vs MLP is apples to apples
        self.encoder = mlp_block(n_inputs, hidden, dropout)
        # two separate linear layers: one for the mean, one for the log-variance
        self.mu = nn.Linear(hidden[-1], latent)
        self.logvar = nn.Linear(hidden[-1], latent)
        # mirror: latent -> 100 -> 500 -> n_inputs; last layer linear (z-scored targets)
        reverse = tuple(reversed(hidden))
        self.decoder = nn.Sequential(
            # no dropout in the decoder, it'd just add noise to the reconstruction
            mlp_block(latent, reverse, dropout=0.0),
            nn.Linear(reverse[-1], n_inputs),
        )
        # same branches as MultiTaskMLP (mtl.py), but reading mu instead of the trunk;
        # heads=() gives a single linear layer per target (mlp_block of () is the identity)
        self.heads = nn.ModuleDict()
        # no hidden head layers = the output layer reads mu directly
        n_head_in = heads[-1] if heads else latent
        for t, (kind, n_out) in self.tasks.items():
            out = (
                # grade can be ordinal; everything else gets a plain linear output
                OrdinalOutput(n_head_in, n_out)
                if kind == "ordinal"
                else nn.Linear(n_head_in, n_out)
            )
            self.heads[t] = nn.Sequential(mlp_block(latent, heads, dropout), out)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        # clamp logvar so exp() can't blow up early on
        return self.mu(h), self.logvar(h).clamp(*LOGVAR_RANGE)

    def forward(self, x: torch.Tensor):
        """Returns (reconstruction, mu, logvar, {target: logits}).

        In training mode z is sampled (reparameterization trick); in eval mode z = mu, so
        validation numbers do not depend on random draws. Heads always read mu.
        """
        mu, logvar = self.encode(x)
        # reparameterization trick: sample z but keep gradients flowing to mu and sigma
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            # at eval time just use the mean, no randomness
            z = mu
        # heads read mu, not z, so predictions don't see sampling noise
        logits = {t: head(mu) for t, head in self.heads.items()}
        return self.decoder(z), mu, logvar, logits


def reconstruction_loss(recon: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Gaussian negative log-likelihood with unit variance, summed over features, mean over tumors."""
    # unit-variance Gaussian = half the squared error, summed over genes
    return 0.5 * ((recon - x) ** 2).sum(dim=1).mean()


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0, I)), summed over latent dimensions, mean over tumors."""
    # closed-form KL against a standard normal prior
    return (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1)).mean()


def kl_weight(epoch: int, beta: float, warmup: int) -> float:
    """beta warmed up linearly: beta * epoch / warmup for the first `warmup` epochs, then beta."""
    if warmup <= 0:
        return beta
    # ramp beta up from 0 so the KL doesn't squash the latent before the decoder learns anything
    return beta * min(1.0, epoch / warmup)


def vae_loss(
    recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    task_loss: torch.Tensor | None = None,
    lam: float = 0.0,
    task_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """reconstruction + beta * KL + lam * task_scale * task_loss.

    Returns (total to backpropagate, {"recon", "kl", "task"} values for logging).
    """
    rec = reconstruction_loss(recon, x)
    kl = kl_divergence(mu, logvar)
    total = rec + beta * kl
    parts = {"recon": rec.item(), "kl": kl.item(), "task": 0.0}
    if task_loss is not None and lam > 0:
        # scale up the task loss so it isn't drowned out by the summed recon loss
        total = total + lam * task_scale * task_loss
        parts["task"] = task_loss.item()
    return total, parts


@torch.no_grad()
def encode_mu(model: VAE, X: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    """Latent means for a whole split, eval mode, batched."""
    model.eval()
    chunks = [model.encode(X[i : i + batch_size])[0] for i in range(0, len(X), batch_size)]
    return torch.cat(chunks).cpu().numpy()


@torch.no_grad()
def reconstruct(model: VAE, X: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    """Decoder output from z = mu for a whole split, eval mode, batched."""
    model.eval()
    chunks = [model(X[i : i + batch_size])[0] for i in range(0, len(X), batch_size)]
    return torch.cat(chunks).cpu().numpy()


def per_feature_r2(X: np.ndarray, recon: np.ndarray) -> float:
    """Validation R^2 per feature, averaged over features (plan: Metrics).

    Each feature's R^2 uses its own mean on these tumors. Features with no variance on
    these tumors are skipped instead of dividing by zero.
    """
    ss_res = ((X - recon) ** 2).sum(axis=0)
    ss_tot = ((X - X.mean(axis=0)) ** 2).sum(axis=0)
    keep = ss_tot > 0
    return float(np.mean(1 - ss_res[keep] / ss_tot[keep]))


def _probe_labels(y: pd.Series, target: str) -> tuple[np.ndarray, np.ndarray]:
    """(mask of labelled tumors, labels as ints): grade 1/2/3 -> 0/1/2, binary stays 0/1."""
    known = y.notna().to_numpy()
    labels = y[known].astype(int).to_numpy()
    return known, labels - 1 if target == "grade" else labels


def _probe_auc(target: str, labels: np.ndarray, p: np.ndarray) -> float:
    if target == "grade":
        return roc_auc_score(labels, p, multi_class="ovr", average="macro")
    return roc_auc_score(labels, p)


def fit_probe(
    Z_train: np.ndarray,
    y_train: pd.DataFrame,
    Z_val: np.ndarray,
    y_val: pd.DataFrame,
    seed: int,
    targets: list[str] = PROBE_TARGETS,
    cs: tuple[float, ...] = PROBE_CS,
) -> dict:
    """The linear probe every arm is scored with (plan: Model, Probe).

    Per target: L2 logistic regression (multinomial for grade) on the training tumors
    labelled for that target, with C chosen on validation ROC-AUC from `cs`. Features are
    standardized on training tumors first, so one C grid suits mu and PCA scores alike.
    class_weight="balanced" mirrors the class-imbalance weights of the MTL heads, so the 0.5
    threshold used for balanced accuracy means the same thing for both models.

    Returns {target: {"model": fitted pipeline, "C": chosen C, "val_auc": float}}.
    """
    probes = {}
    for t in targets:
        known_tr, lab_tr = _probe_labels(y_train[t], t)
        known_va, lab_va = _probe_labels(y_val[t], t)
        best = None
        for c in cs:
            model = make_pipeline(
                # standardize first so one C grid works for both mu and PCA scores
                StandardScaler(),
                # plain L2 logistic regression, balanced like the MTL heads
                LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=seed),
            ).fit(Z_train[known_tr], lab_tr)
            auc = _probe_auc(t, lab_va, probe_proba(model, Z_val[known_va], t))
            # pick C on validation AUC, never on test
            if best is None or auc > best["val_auc"]:
                best = {"model": model, "C": c, "val_auc": auc}
        probes[t] = best
    return probes


def probe_proba(model, Z: np.ndarray, target: str) -> np.ndarray:
    """P(positive), shape (n,), for binary targets; P(each grade), shape (n, 3), for grade."""
    p = model.predict_proba(Z)
    return p if target == "grade" else p[:, 1]


def probe_probabilities(probes: dict, Z: np.ndarray) -> dict[str, np.ndarray]:
    """{target: probabilities} for every tumor, in the format of mtl.to_probabilities,
    so train_mtl.evaluate_biomarkers can score them."""
    return {t: probe_proba(p["model"], Z, t) for t, p in probes.items()}
