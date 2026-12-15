# VAE Experiment Plan

After speaking with our professor and looking into generative models trained on omic data, we have decided to add an additional model, a VAE, despite it not being in our originial docs/proposal.md.   

## Questions

1. **Ablation:** does adding the supervised objective to a VAE (semi-supervised)
   make its latent space predict the five biomarkers better than a VAE trained
   only on reconstruction (unsupervised), with the same linear probe on both?
   Both are compared with the existing models, holding the data split and target-specific evaluation fixed, as
   the checkpoint ablation requires.
2. **Input:** which input works best for each arm: Wilcoxon top 1,000 or 5,000
   genes (label-based), top 1,000 or 5,000 genes by variance (label-free), or the
   first 500 principal components (label-free)? All of them are also compared
   with all genes.
3. **Cohort risk:** does the latent space mostly separate tumors by cohort
   (GSE96058 RNAlater versus GSE81538 flash-frozen) or by biology (PAM50, ER)?
   This is the risk named in [checkpoint.md](checkpoint.md).

## Data

- Frozen seed-42 split from `split.py`: 2,618 training and 655 validation tumors
  from GSE96058. All 405 GSE81538 tumors are held out.
- **GSE81538 is held out from training.** Its expression and labels are not used to
  train the VAE, fit scalers, rank or select genes, early-stop, or choose
  settings. It is encoded only after all settings are frozen, for the final test
  and for the latent-space analysis in step 5.
- Labels are missing for some tumors (Ki67 is labeled for 310 of 655 validation
  tumors). The supervised loss skips missing labels per target. The
  reconstruction loss uses every training tumor.

## Inputs

Every fitted step learns from training tumors only and is applied unchanged to
validation and test, the same way `features.py` already works.

| Input | Genes | Selection | Uses labels? |
|---|---|---|---|
| `all` | all ~16,056 retained genes | none | no |
| `wilcoxon1000` | 1,000 | existing `rank_genes`: Wilcoxon rank-sum per binary target, Kruskal-Wallis for grade | yes, training labels |
| `wilcoxon5000` (new) | 5,000 | the first 5,000 genes of the same `rank_genes` order as `wilcoxon1000`, so it contains all of `wilcoxon1000` | yes, training labels |
| `var1000` (new) | 1,000 | highest variance of log2(FPKM + 0.1) across training tumors, computed before z-scoring | no |
| `var5000` (new) | 5,000 | the 5,000 highest-variance genes, ranked the same way as `var1000`; the same selection as the separate autoencoder models' input | no |
| `pca500` | 500 components from all ~16,056 genes | existing `pca500`: genes z-scored, then the first 500 principal components, both fit on training tumors | no |

`all`, `wilcoxon1000`, `wilcoxon5000`, `var1000` and `var5000` are then z-scored per gene, with the scaler
fit on training tumors. `pca500` is used as `features.py` already produces it:
the components are not rescaled, so MSE on them stays close to MSE on the
z-scored genes for the variance the 500 components keep. Sample-wise (`_sw`)
inputs are not part of this plan.

`wilcoxon1000` and `wilcoxon5000` use training labels to choose genes. So the
unsupervised arm on those inputs is not fully label-free. `var1000`, `var5000`,
`pca500` and `all` are the label-free unsupervised cases, and results are
reported with this caveat.

## Model

- **Encoder:** the same funnel as the MTL trunk for that input (the smaller trunk
  `SHARED_FOR_ALL_GENES` for `all`, and the default (500, 100) trunk for the
  1,000- and 5,000-gene inputs and `pca500`). It outputs the latent mean μ and log-variance.
- **Decoder:** mirrors the encoder. It uses a Gaussian likelihood on the input
  features (MSE reconstruction): the z-scored genes, or for `pca500` the 500
  component scores.
- **Loss:** reconstruction + β·KL + λ·`masked_task_loss`. KL is warmed up linearly
  over the first 50 epochs.
- **Heads (arm B only):** the MTL heads from `mtl.py`, attached to μ. They keep
  the existing class-imbalance weights. The grade head and dropout are fixed to the
  best MTL setting (`softmax` grade, dropout 0.3, no PAM50 head), so differences
  come from the VAE and not from head choices. These heads exist only to supply the
  supervised loss and the early-stopping signal during training. Reported
  predictions come from the probe below, not from the heads.
- **Probe (arms A, B and C):** after training, one L2 logistic regression per
  target (multinomial for grade) is fit on the training μ of the tumors labeled for
  that target. C is chosen on validation from {0.01, 0.1, 1, 10}. Every arm gets
  the same probe, so A versus B differs only in the supervised loss and not in how
  predictions are made.
- **Early stopping:** patience counts only after the 50-epoch KL warmup ends, so
  no run stops while β is still increasing. Every run trains for at least 50
  epochs.

## Arms

| Arm | λ | How biomarkers are predicted | Early stopping |
|---|---|---|---|
| A. Unsupervised VAE | 0 | Linear probe on μ | validation reconstruction + β·KL at the run's full β (the β-weighted objective, not the true ELBO unless β = 1); label-free |
| B. Semi-supervised VAE | 1 | Linear probe on μ (heads trained jointly with the VAE are used only for the loss and for early stopping) | mean validation ROC-AUC of the five biomarkers from the MTL training heads, as in `train_mtl.py` |
| C. PCA control | n/a | Linear probe on PCA of the input with as many components as the latent size | n/a |

Arm C tests whether the unsupervised VAE latent space (arm A) predicts better
than PCA of the same size, with the input and probe held fixed. For `pca500`,
arm C is simply the first 32 or 64 of its components, because PCA components are
nested.

Existing comparators are not rerun. Their numbers come from the current reports:
the MTL MLP ([mtl_test_summary.csv](../reports/mtl_test_summary.csv),
[all_test_comparison.csv](../reports/all_test_comparison.csv)), single-task
MLPs and XGBoost ([experiments/README.md](../experiments/README.md)), and
the separate autoencoder models from notebooks 3.0 and 3.1 (below).

### Separate autoencoder models

These are the closest existing models to this plan. All three use the top 5,000
genes by training variance, z-scored on training tumors, with a 64-unit
embedding and seed 42. ROC-AUC on GSE81538 (n = 405), from
[experiments/README.md](../experiments/README.md):

| Model | Matches arm | ER | PgR | HER2 | Ki67 | Grade | Mean |
|---|---|---:|---:|---:|---:|---:|---:|
| PCA-64 + logistic regression | C | 0.978 | 0.946 | 0.946 | 0.910 | 0.896 | 0.935 |
| Denoising autoencoder + logistic regression | A | 0.981 | 0.948 | 0.941 | 0.903 | 0.898 | 0.934 |
| Supervised autoencoder, fine-tuned | B | 0.978 | 0.952 | 0.947 | 0.894 | 0.905 | 0.935 |

Sources: [3.0_ae_linear_probe.csv](../reports/3.0_ae_linear_probe.csv),
[3.1_sae_embedding_probes.csv](../reports/3.1_sae_embedding_probes.csv),
[3.1_sae_finetuned_test_metrics.csv](../reports/3.1_sae_finetuned_test_metrics.csv).
3.1 also reports the supervised autoencoder's embedding with a linear probe,
which is the closest match to how arm B is scored here.

How this plan differs from the separate autoencoder models:

- **Variational:** the encoder outputs a distribution (μ and log-variance) with a
  KL penalty weighted by β. The separate autoencoder is deterministic and denoising
  (input mask 0.2).
- **Inputs:** `var5000` uses the same gene selection as the separate
  autoencoder models (top 5,000 genes by training variance), so on that input the
  comparison holds the input fixed. The other inputs are compared across inputs,
  not paired.
- **Supervised heads:** arm B trains with the MTL heads from `mtl.py`. The separate
  supervised autoencoder uses single linear heads, starts from the pretrained
  autoencoder (`ae64`), and weights reconstruction at 0.1.
- **Seeds:** the separate models' test rows are seed 42 only. This plan scores every finalist
  at seeds 42, 43 and 44.


PCA-64, the denoising autoencoder and the supervised autoencoder all reach a
mean test ROC-AUC of about 0.935. So, at least for the top 5,000 genes, a
64-dimensional embedding has not yet beaten linear PCA. Arm C checks whether
that also holds for the VAE.

## Grid and training

| Setting | Values |
|---|---|
| Input | `all`, `wilcoxon1000`, `wilcoxon5000`, `var1000`, `var5000`, `pca500` |
| Latent size | 32, 64 |
| β | 0.1, 1 |
| Arm | A, B (C is run once per input and latent size) |
| Seeds | 42, 43, 44 |

That is 144 VAE runs. Other settings follow `TrainConfig` defaults: Adam,
lr 1e-3, up to 300 epochs, patience 20.

## Procedure

1. Add `wilcoxon5000`, `var1000` and `var5000` to `features.py` and regenerate
   the features. `pca500` already exists and is reused unchanged.
2. Run the grid on training and validation only. Log every run, including
   failures, to `reports/vae_sweep_results.csv`.
3. **Selection:** for each arm and input, pick the setting with the best mean
   validation ROC-AUC over the five biomarkers, averaged across seeds. That gives
   twelve finalists, plus arm C at the matching latent size.
4. **Test, once:** score each finalist on GSE81538 at every seed. Use the same
   metrics and bootstrap confidence intervals as
   `held_out_test_mtl.py`/`compare_test_all_models.py`, plus paired differences against
   the MTL MLP.
5. **Latent analysis**, on the selected models for each input:
   - Cohort separability: cross-validated ROC-AUC of a logistic regression that
     predicts cohort from μ, compared with the same classifier on PCA of the input.
     0.5 means no cohort signal.
   - PCA/UMAP plots of μ, colored by cohort, PAM50 and ER.

## Metrics

- **Primary:** per-target ROC-AUC, and the mean across the five biomarkers.
- **Secondary:** balanced accuracy, macro-F1, sensitivity and specificity, with
  the definitions from checkpoint.md.
- **Reconstruction:** per-gene validation R², averaged over genes, so inputs of
  different sizes can be compared. For `pca500` the VAE reconstructs component
  scores, not genes, so its R² is computed on the 500 components and reported
  separately, not ranked against the gene inputs.
- **Evidence rule:** a difference counts only when its paired bootstrap 95% CI
  excludes 0. Otherwise it is reported as no detectable difference.

## Expectations

Written down before running:

- Arm B will be within the CI of the MTL MLP on ER, PgR and HER2. Any gain is most
  likely on Ki67, which has the most missing labels and the lowest current AUC.
- Arm A will trail arm B, most on HER2 and grade, whose signals are a small part of
  total expression variance.
- `wilcoxon1000` will be best for arm B. `var1000` will be close to it for arm A,
  because the highest-variance genes carry the main ER and proliferation axes.
  `pca500` will be close to `var1000` for arm A for the same reason, since its
  top components carry those axes.
- The cohort classifier will separate cohorts well above 0.5 on both μ and PCA.
  So a cohort effect is expected. The question is whether it is smaller in the
  latent space.

## Out of scope

Training on GSE81538 expression, PAM50 or survival heads, sample-wise inputs,
and hyperparameters beyond the grid. Any of these would be a new, separately
documented experiment.

## Deviations

- Change MLP head to a linear head to provide as a better comparison to the denoiser autoencoder
