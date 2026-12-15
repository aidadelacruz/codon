# Held-out test set (GSE81538, n = 405): model comparison

## Test ROC-AUC

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe | TabPFN-Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.980 | 0.976 | 0.973 | 0.978 | **0.981** | 0.978 | 0.975 | 0.971 | 0.969 | 0.978 |
| PgR | 0.962 | 0.933 | 0.943 | 0.946 | 0.948 | 0.952 | 0.935 | 0.942 | 0.929 | **0.964** |
| HER2 | 0.968 | 0.944 | 0.940 | 0.946 | 0.941 | 0.947 | 0.945 | 0.927 | 0.925 | **0.969** |
| Ki67 | 0.909 | 0.868 | 0.833 | 0.910 | 0.903 | 0.894 | 0.895 | 0.818 | 0.832 | **0.911** |
| Grade | 0.877 | 0.876 | 0.860 | 0.896 | 0.898 | **0.905** | 0.867 | 0.844 | 0.815 | 0.875 |
| **Mean** | **0.939** | 0.919 | 0.910 | 0.935 | 0.934 | 0.935 | 0.923 | 0.900 | 0.894 | **0.939** |

## Test balanced accuracy

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe | TabPFN-Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.873 | 0.832 | 0.932 | **0.962** | 0.958 | 0.954 | 0.957 | 0.900 | 0.883 | 0.898 |
| PgR | 0.877 | 0.819 | 0.887 | 0.901 | **0.902** | 0.889 | 0.886 | 0.891 | 0.852 | 0.889 |
| HER2 | **0.889** | 0.848 | 0.886 | 0.881 | 0.873 | 0.864 | 0.877 | 0.861 | 0.863 | 0.880 |
| Ki67 | 0.693 | 0.700 | **0.760** | 0.727 | 0.723 | 0.740 | 0.692 | 0.737 | 0.743 | 0.704 |
| Grade | 0.572 | 0.620 | 0.606 | **0.724** | 0.723 | 0.704 | 0.631 | 0.617 | 0.593 | 0.577 |
| **Mean** | 0.781 | 0.764 | 0.814 | **0.839** | 0.836 | 0.830 | 0.809 | 0.801 | 0.787 | 0.790 |

## Test macro F1

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe | TabPFN-Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.904 | 0.861 | 0.914 | **0.941** | 0.935 | 0.916 | 0.929 | 0.904 | 0.902 | 0.920 |
| PgR | 0.901 | 0.840 | 0.899 | 0.889 | 0.894 | 0.877 | 0.875 | 0.903 | 0.879 | **0.914** |
| HER2 | **0.912** | 0.880 | 0.865 | 0.865 | 0.843 | 0.883 | 0.843 | 0.888 | 0.885 | 0.908 |
| Ki67 | 0.638 | 0.650 | **0.756** | 0.688 | 0.683 | 0.701 | 0.637 | 0.722 | 0.735 | 0.655 |
| Grade | 0.565 | 0.616 | 0.412 | 0.701 | 0.697 | **0.705** | 0.625 | 0.625 | 0.602 | 0.579 |
| **Mean** | 0.784 | 0.770 | 0.769 | **0.817** | 0.810 | 0.816 | 0.782 | 0.808 | 0.800 | 0.795 |

## Test sensitivity

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe | TabPFN-Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | **0.991** | 0.986 | 0.949 | 0.960 | 0.954 | 0.932 | 0.947 | 0.966 | 0.978 | 0.988 |
| PgR | 0.990 | 0.986 | 0.963 | 0.913 | 0.924 | 0.906 | 0.904 | 0.965 | 0.986 | **0.995** |
| HER2 | 0.791 | 0.709 | 0.853 | 0.837 | 0.849 | 0.756 | **0.864** | 0.740 | 0.752 | 0.771 |
| Ki67 | 0.983 | 0.969 | 0.764 | 0.960 | 0.966 | 0.977 | **0.985** | 0.837 | 0.795 | 0.975 |
| Grade | 0.572 | 0.620 | 0.606 | **0.724** | 0.723 | 0.704 | 0.631 | 0.617 | 0.593 | 0.577 |
| **Mean** | 0.865 | 0.854 | 0.827 | 0.879 | **0.883** | 0.855 | 0.866 | 0.825 | 0.821 | 0.861 |

## Test specificity

| Biomarker | XGBoost | Single-task MLP | MTL MLP | PCA-64 + probe | AE + probe | Supervised AE | VAE + probe | Supervised VAE (mtl-mlp head) + probe | Supervised VAE (linear heads) + probe | TabPFN-Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ER | 0.756 | 0.679 | 0.915 | 0.963 | 0.963 | **0.976** | 0.967 | 0.833 | 0.789 | 0.809 |
| PgR | 0.764 | 0.652 | 0.812 | **0.889** | 0.880 | 0.872 | 0.869 | 0.818 | 0.718 | 0.783 |
| HER2 | 0.986 | 0.986 | 0.918 | 0.925 | 0.897 | 0.972 | 0.890 | 0.982 | 0.975 | **0.990** |
| Ki67 | 0.403 | 0.430 | **0.755** | 0.494 | 0.481 | 0.502 | 0.400 | 0.636 | 0.691 | 0.433 |
| Grade | 0.842 | **0.852** | 0.769 | – | – | – | 0.829 | 0.842 | 0.833 | 0.837 |
| **Mean** | 0.750 | 0.720 | **0.834** | – | – | – | 0.791 | 0.822 | 0.801 | 0.770 |

## Models

| Model | Input | Seeds | 95% CI |
|---|---|---:|---|
| XGBoost | wilcoxon1000 | 3 | paired bootstrap |
| Single-task MLP | wilcoxon1000 | 3 | paired bootstrap |
| MTL MLP | wilcoxon1000 | 3 | paired bootstrap |
| PCA-64 + probe | top-5,000 variance genes (= var5000) | 1 | none (metrics only) |
| AE + probe | top-5,000 variance genes (= var5000) | 1 | none (metrics only) |
| Supervised AE | top-5,000 variance genes (= var5000) | 1 | none (metrics only) |
| VAE + probe | wilcoxon1000 | 3 | paired bootstrap |
| Supervised VAE (mtl-mlp head) + probe | wilcoxon1000 | 3 | paired bootstrap |
| Supervised VAE (linear heads) + probe | wilcoxon1000 | 3 | paired bootstrap |
| TabPFN-Wide | wilcoxon1000 | 3 | paired bootstrap |

Estimates are means over seeds. Bold: best in the row (ties at 3 decimals all bold). Binary targets use threshold 0.5; grade uses one-vs-rest macro ROC-AUC and the argmax class (balanced accuracy = sensitivity = mean recall over grades 1-3; specificity = mean one-vs-rest specificity). Mean = mean of the five biomarkers; – = not saved (grade specificity of the separate autoencoder models, and so their mean). CIs (in test_comparison_table.csv) are 95% percentile bootstrap over test tumors (2,000 resamples, the same draws for every model); paired differences are in all_test_comparison_differences.csv. The separate autoencoder models saved one seed and no per-tumor predictions, so they have no CI and are not in the paired differences; a gap to them is not tested.
