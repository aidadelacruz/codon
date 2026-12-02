# Interpretability Plan

This specifies the interpretation plan for our three deep-model families: the **multi-task perceptron** (`MultiTaskMLP`), **embedded autoencoder**, and **TabPFN-Wide**.

## Question and expectations

The input is transformed tumor gene expression, not a nucleotide sequence. Across all three model families, biomarker heads should rely on distributed expression patterns and rank canonical marker genes highly:

| Target | Expected marker genes / pattern |
|---|---|
| ER | `ESR1`, `GATA3`, `FOXA1` |
| PgR | `PGR`, `ESR1` |
| HER2 | `ERBB2`, `GRB7`, `STARD3`, `PGAP3` |
| Ki67-high and grade | `MKI67`, `TOP2A`, `BIRC5` and proliferation-associated expression |

When comparing input representations from our multi-task perceptron pipeline (`all` 16,056 genes, `wilcoxon1000`, and `pca500`, each with and without sample-wise `_sw` normalization), we expect models to recover these same core markers once attributions are mapped back to gene space. Reconstruction pretraining in the embedded autoencoder should organize correlated co-expression modules in its bottleneck before supervised classification, and TabPFN-Wide should rank these canonical markers highly within its gene input (`wilcoxon1000` and `all`, each ± `_sw`, matching the other families), both by permutation importance and by attention from its label token. Because TabPFN-Wide is never trained on our tumors, marker reliance would have to come from how it compares test tumors with the labeled context; we expect it to find the same markers as the trained models, and a failure to do so would itself be a finding.

These are pre-registered hypotheses for the planned interpretation study based on team literature notes and known marker biology, not claims that a high-ranked gene is causal. Existing `reports/mtl_*` IG/GSEA outputs in the repository are preview/exploratory evidence only and will not be presented as confirmatory findings from this plan.

A shortcut or spurious signal would include cohort/sequencing-instrument or preservation effects (which may surface in `all` vs `_sw` comparisons), label missingness, or a small set of unrelated genes dominating a prediction. There is a distribution-shift risk because models are trained on GSE96058 and evaluated on the differently prepared and differently labeled GSE81538 cohort. Because a label-protocol difference is not necessarily a model failure, we will report it separately from possible batch effects.

## Methods

### Input-level attribution: Integrated Gradients

For differentiable models (**multi-task perceptron** and **embedded autoencoder**), run Integrated Gradients (IG) using the training-set mean-expression vector as the baseline, explaining each binary biomarker logit and the prespecified grade score. Report both signed attributions (direction) and absolute attributions (magnitude), aggregate across examples without hiding between-sample variation, and rank the canonical marker genes above. Attributions always map back to original gene space: directly in per-gene z-scored or `_sw` space for `all` and `wilcoxon1000`, and through the frozen training-fit scaler and PCA linear layers for `pca500` (consistent with `breast_cancer_mlp/modeling/gene_analysis_mtl.py`). Compare whether `_sw` normalization and feature selection (`all` vs `wilcoxon1000` vs `pca500`) alter top marker ranks and signed expression direction. The results from the integrated gradients can then be used in a Gene Set Enrichment Analysis (GSEA), to better understand how gene expression differs between true positives and false negatives. Additionally, a Kaplan-Meier curve with cox regression can help determine if the false negatives from our model had lower survival rates compared to those the model accurately predicted.  

For **TabPFN-Wide**, IG is not used: before the transformer, TabPFN applies its own preprocessing (per-gene quantile transforms fit on the context), which is not differentiable, so gradients with respect to our gene inputs are not reliable. Instead:

1. **Permutation importance (primary).** For each gene of the `wilcoxon1000` input (± `_sw`) and each biomarker, shuffle that gene's values across validation tumors (context unchanged), recompute validation ROC-AUC, and record the drop; repeat each shuffle 5 times and report mean ± sd. This measures what changes the prediction, comparable in role to IG for the other two families. For `all`, one forward pass per gene and repeat (16,056 × 5 per biomarker) is not feasible, so `all` is interpreted with label attention and the deletion test only.
2. **Label attention (secondary, model-internal).** TabPFN-Wide gives each gene its own token, so the attention from each tumor's label token to each gene, averaged over layers and validation tumors, ranks genes by what the model reads when forming its prediction (`label_attention()` in `breast_cancer_mlp/modeling/tabpfn_wide.py`; notebook 3.0, section 8). Attention is not importance (Jain & Wallace, 2019), so it is reported alongside permutation importance and the deletion test, never alone.

We explicitly report that the attribution method differs by model family, and compare marker ranks across methods rather than raw scores.

For all confirmatory analysis, follow the frozen-split protocol: select models, input representations, and analysis settings on GSE96058 validation only; debug explanations on validation errors first; and evaluate once on the held-out GSE81538 cohort after all models and thresholds are frozen.

### Representation-level probe

Fit one regularized linear probe per target using training-only embeddings and observed training labels from:
1. **Multi-task perceptron:** the shared 100-unit trunk layer across its input representations (`all`, `wilcoxon1000`, `pca500`, each ± `_sw`).
2. **Embedded autoencoder:** the bottleneck layer, comparing training-split reconstruction pretraining vs randomly initialized encoders and `all` vs `wilcoxon1000` (± `_sw`).
3. **TabPFN-Wide:** its final-layer label-token representation (`get_embeddings()`, 192 dimensions), comparing TabPFN v2 vs `wide-v2-5k` weights, with training embeddings cross-fitted.

Report validation probe ROC-AUC alongside observed label counts as a descriptive test of linear recoverability, not biological meaning or causality. Compare probe performance with each model's own predictions.

## Sanity checks

1. **Weight randomization:** For every model, randomize all learned weights while keeping the training-fit input transforms fixed, recompute attributions, and compare rank correlation and top-gene overlap with the fitted model. Attributions should change materially. TabPFN-Wide's weights are open and loaded locally, so its network can be re-initialized and the label attention recomputed. A randomized TabPFN predicts at chance, so its permutation importances should collapse to about zero for every gene; that is the expected result, not a failure.
2. **Deletion test:** For each model family and target, mask the top 1%, 5%, and 10% of genes selected by its attribution/importance ranking back to their training-set mean (projected back to gene space for `pca500`; for TabPFN-Wide, which reads per-gene z-scores, this is setting the gene to 0 in the validation tumors only, context unchanged). Measure target-logit/probability change and compare against repeated size-matched random-gene deletions. A larger, directionally consistent effect than random deletion supports input dependence, not causal validity; correlated-gene substitution and off-manifold perturbations limit interpretation.
3. **Positive-control markers:** Report ranks and expression direction for the expected markers. Failure to rank a marker is not automatically a model defect because correlated genes can substitute for it; it is a discrepancy to investigate.




