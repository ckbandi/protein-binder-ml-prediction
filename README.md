# Protein binder prediction using machine learning

A reproducible classical machine learning proof-of-concept for prioritizing protein binders using simulated sequence- and structure-derived features.

## Scientific objective

Can sequence and structural descriptors help predict binary binding outcomes and prioritize candidates for experimental screening? This project uses 2,000 synthetic protein profiles with seven descriptors: length, hydrophobicity, net charge, pLDDT, interface PAE, interface area and hydrogen-bond count. Binding labels are sampled from a simulated probability model. No experimental measurements or actual predicted structures are used.

## Workflow

1. Generate reproducible synthetic data and inspect data quality.
2. Create a stratified 80:20 train/test split; perform EDA on training data.
3. Fit a standardized logistic regression baseline and compare against a prevalence-only null model.
4. Examine binned binding rates and introduce squared net charge to capture a nonlinear relationship.
5. Compare logistic regression, decision trees and random forests using stratified five-fold cross-validation.
6. Explore L2 regularization and tree depth; perform a full random forest grid search.
7. Select unregularized feature-engineered logistic regression, refit on all training data and evaluate on the test set.

![Training-set feature relationships](figures/feature_binding_relationships.png)

## Results

| Test metric | Baseline | Final model |
|---|---:|---:|
| Accuracy | 0.8350 | 0.8550 |
| Precision | 0.5385 | 0.6667 |
| Recall | 0.2059 | 0.2941 |
| F1 | 0.2979 | 0.4082 |
| ROC-AUC | 0.7488 | 0.7844 |
| Binary cross-entropy | 0.3984 | 0.3731 |

![Test performance](figures/final_model_performance.png)

Mean validation ROC-AUC was 0.7618 for baseline logistic regression, 0.7875 for feature-engineered logistic regression, 0.5704 for an unrestricted decision tree and 0.7181 for an unrestricted random forest. The original full random forest grid search yielded 0.7483 (max_depth=7, min_samples_leaf=10, n_estimators=50). The full grid search is included in the original script.

![Random forest depth optimization](figures/random_forest_optimization.png)

The squared-charge feature improved ranking and reduced log loss. At the default threshold, the final model identified 20 of 68 binders versus 14 for the baseline. This threshold still misses many positives.

## Run locally

Install the dependencies and run the original script:

```bash
python -m pip install -r requirements.txt
python protein_binder_prediction.py
```

Alternatively, open `protein_binder_prediction.ipynb` in Jupyter or Colab and execute the cells in order. The full grid search evaluates 60 parameter combinations across five folds and can take several minutes. The original script displays figures rather than saving them. The included figures and CSVs are supporting outputs from the earlier formatted version of this analysis.

## Limitations

- The original learning code retains its simple correlation-pair ranking, which can miss strong negative correlations or mishandle ties. Its printed cross-validation log-loss signs are not fully consistent; the comparison table converts both train and validation scores to positive loss.
- Synthetic relationships are illustrative, not experimentally established. The simulation favors models capable of capturing its generating relationships.
- The test set was inspected during baseline evaluation; it is not a completely untouched external validation set.
- Cross-validation model selection can introduce optimistic estimates. No statistical significance or external generalization is claimed.
- Real protein datasets require attention to sequence similarity, target identity, experimental conditions and leakage-aware splits.

## Tools

Python, NumPy, pandas, SciPy, scikit-learn and Matplotlib.
