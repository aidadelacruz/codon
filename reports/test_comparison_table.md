# Held-out test set (GSE81538, n = 405): model comparison

## Test ROC-AUC

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.980 | 0.978 | 0.973 | 0.978 | **0.981** | 0.978 | 0.978 | 0.978 | 0.979 |
| PgR | **0.962** | 0.933 | 0.943 | 0.946 | 0.948 | 0.952 | 0.948 | 0.944 | 0.940 |
| HER2 | **0.968** | 0.944 | 0.940 | 0.946 | 0.941 | 0.947 | 0.907 | 0.930 | 0.933 |
| Ki67 | 0.909 | 0.868 | 0.833 | **0.910** | 0.903 | 0.894 | 0.893 | 0.879 | 0.867 |
| Grade | 0.877 | 0.876 | 0.860 | 0.896 | 0.898 | **0.905** | 0.883 | 0.882 | 0.875 |
| **Mean** | **0.939** | 0.920 | 0.910 | 0.935 | 0.934 | 0.935 | 0.922 | 0.922 | 0.919 |

## Test balanced accuracy

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.873 | 0.948 | 0.932 | **0.962** | 0.958 | 0.954 | 0.944 | 0.928 | 0.934 |
| PgR | 0.877 | 0.819 | 0.887 | 0.901 | **0.902** | 0.889 | 0.899 | 0.862 | 0.846 |
| HER2 | **0.889** | 0.848 | 0.886 | 0.881 | 0.873 | 0.864 | 0.819 | 0.834 | 0.834 |
| Ki67 | 0.693 | 0.700 | **0.760** | 0.727 | 0.723 | 0.740 | 0.741 | 0.734 | 0.748 |
| Grade | 0.572 | 0.620 | 0.606 | **0.724** | 0.723 | 0.704 | 0.663 | 0.648 | 0.638 |
| **Mean** | 0.781 | 0.787 | 0.814 | **0.839** | 0.836 | 0.830 | 0.813 | 0.801 | 0.800 |

## Test macro F1

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.904 | 0.937 | 0.914 | **0.941** | 0.935 | 0.916 | 0.916 | 0.928 | 0.937 |
| PgR | **0.901** | 0.840 | 0.899 | 0.889 | 0.894 | 0.877 | 0.892 | 0.889 | 0.874 |
| HER2 | **0.912** | 0.880 | 0.865 | 0.865 | 0.843 | 0.883 | 0.779 | 0.870 | 0.873 |
| Ki67 | 0.638 | 0.650 | **0.756** | 0.688 | 0.683 | 0.701 | 0.705 | 0.702 | 0.718 |
| Grade | 0.565 | 0.616 | 0.412 | 0.701 | 0.697 | **0.705** | 0.643 | 0.663 | 0.653 |
| **Mean** | 0.784 | 0.785 | 0.769 | **0.817** | 0.810 | 0.816 | 0.787 | 0.810 | 0.811 |

## Test sensitivity

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | **0.991** | 0.965 | 0.949 | 0.960 | 0.954 | 0.932 | 0.941 | 0.970 | 0.977 |
| PgR | **0.990** | 0.986 | 0.963 | 0.913 | 0.924 | 0.906 | 0.924 | **0.990** | 0.986 |
| HER2 | 0.791 | 0.709 | **0.853** | 0.837 | 0.849 | 0.756 | 0.795 | 0.682 | 0.678 |
| Ki67 | **0.983** | 0.969 | 0.764 | 0.960 | 0.966 | 0.977 | 0.964 | 0.941 | 0.946 |
| Grade | 0.572 | 0.620 | 0.606 | **0.724** | 0.723 | 0.704 | 0.663 | 0.648 | 0.638 |
| **Mean** | 0.865 | 0.850 | 0.827 | 0.879 | **0.883** | 0.855 | 0.857 | 0.846 | 0.845 |

## Test specificity

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.756 | 0.931 | 0.915 | 0.963 | 0.963 | **0.976** | 0.947 | 0.886 | 0.890 |
| PgR | 0.764 | 0.652 | 0.812 | **0.889** | 0.880 | 0.872 | 0.875 | 0.735 | 0.707 |
| HER2 | 0.986 | 0.986 | 0.918 | 0.925 | 0.897 | 0.972 | 0.843 | 0.986 | **0.991** |
| Ki67 | 0.403 | 0.430 | **0.755** | 0.494 | 0.481 | 0.502 | 0.518 | 0.528 | 0.550 |
| Grade | 0.842 | 0.852 | 0.769 | – | – | – | 0.846 | **0.856** | 0.852 |
| **Mean** | 0.750 | 0.770 | **0.834** | – | – | – | 0.806 | 0.798 | 0.798 |

## Models

| Model | Input | Seeds | 95% CI |
|---|---|---:|---|
| XGBoost | wilcoxon1000 | 3 | paired bootstrap |
| Single-task MLP | wilcoxon1000 | 3 | paired bootstrap |
| MTL MLP | wilcoxon1000 | 3 | paired bootstrap |
| PCA-64 + probe | top-5,000 variance genes (= var5000) | 1 | none (metrics only) |
| AE + probe | top-5,000 variance genes (= var5000) | 1 | none (metrics only) |
| Supervised AE | top-5,000 variance genes (= var5000) | 1 | none (metrics only) |
| VAE + probe | var5000 | 3 | paired bootstrap |
| Supervised VAE (mtl-mlp head) + probe | var5000 | 3 | paired bootstrap |
| Supervised VAE (linear heads) + probe | var5000 | 3 | paired bootstrap |

Estimates are means over seeds. Bold: best in the row (ties at 3 decimals all bold). Binary targets use threshold 0.5; grade uses one-vs-rest macro ROC-AUC and the argmax class (balanced accuracy = sensitivity = mean recall over grades 1-3; specificity = mean one-vs-rest specificity). Mean = mean of the five biomarkers; – = not saved (grade specificity of the separate autoencoder models, and so their mean). CIs (in test_comparison_table.csv) are 95% percentile bootstrap over test tumors (2,000 resamples, the same draws for every model); paired differences are in all_test_comparison_differences.csv. The separate autoencoder models saved one seed and no per-tumor predictions, so they have no CI and are not in the paired differences; a gap to them is not tested.
