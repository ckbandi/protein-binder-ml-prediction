# Protein binder prediction using machine learning: A synthetic data study

A reproducible classical machine learning proof-of-concept for prioritizing protein binders using simulated sequence- and structure-derived features.

## Scientific objective

Can sequence and structural descriptors help predict binary binding outcomes and prioritize candidates for experimental screening?

This project uses 2,000 synthetic protein profiles with seven descriptors: length, hydrophobicity, net charge, pLDDT, interface PAE, interface area and hydrogen-bond count. Binding labels are sampled from a simulated probability model. No experimental measurements or actual predicted structures are used.

## Workflow

1. Generate reproducible synthetic data and inspect data quality.
2. Create a stratified 80:20 train/test split and perform exploratory data analysis (EDA) on training data.
3. Fit a standardized logistic regression baseline and compare against a prevalence-only null model.
4. Examine binned binding rates and introduce squared net charge to capture a nonlinear relationship.
5. Compare logistic regression, decision trees and random forests using stratified five-fold cross-validation.
6. Explore L2 regularization and tree depth; perform a full random forest grid search.
7. Select unregularized feature-engineered logistic regression, refit on all training data and evaluate on the test set.

## Exploratory data analysis and feature engineering

The relationship between individual protein descriptors and binding outcomes was examined using binned binding rates. Binned binding rates recovered the nonlinear net charge relationship intentionally introduced during data simulation, demonstrating how exploratory data analysis can guide feature engineering.

![Training-set feature relationships](figures/feature_binding_relationships.png)

## Results

### Model comparison and selection

| Model | Mean validation ROC-AUC |
|---|---:|
| Baseline logistic regression | 0.7618 |
| Decision tree (untuned) | 0.5704 |
| Random forest (untuned) | 0.7181 |
| Random forest (tuned) | 0.7483 |
| **Feature-engineered logistic regression** | **0.7875** |

Feature-engineered logistic regression was selected as the final model based on its superior mean validation ROC-AUC and low training-validation performance gap.

### Final model test performance

| Test metric | Baseline | Final model |
|---|---:|---:|
| Accuracy | 0.8350 | 0.8550 |
| Precision | 0.5385 | 0.6667 |
| Recall | 0.2059 | 0.2941 |
| F1 | 0.2979 | 0.4082 |
| ROC-AUC | 0.7488 | 0.7844 |
| Binary cross-entropy | 0.3984 | 0.3731 |

![Test performance](figures/final_model_performance.png)

The introduction of the squared net charge feature improved ranking performance and reduced log loss. The final model achieved a test ROC-AUC of 0.7844 and a binary cross-entropy loss of 0.3731, representing a 4.8% relative improvement in ROC-AUC and a 6.4% reduction in log loss compared with the baseline.

At the default classification threshold, the final model identified 20 of 68 binders compared with 14 for the baseline, representing a 42.9% relative improvement in recall. However, the model still misses many actual binders at this threshold.

### Final model generalization

| Dataset | ROC-AUC |
|---|---:|
| Mean training (cross-validation) | 0.7992 |
| Mean validation (cross-validation) | 0.7875 |
| Held-out test set | 0.7844 |

The consistency between training, validation and test performance suggests limited overfitting within the synthetic dataset.

## Hyperparameter optimization and regularization

### Logistic regression — L2 regularization

The effect of regularization strength on training and validation performance was investigated by varying the inverse regularization parameter, C. L2 regularization did not provide a meaningful improvement in validation ROC-AUC over the unregularized feature-engineered model.

![L2 regularization](figures/l2_regularization.png)

### Decision tree — Depth optimization

The unrestricted decision tree exhibited substantial overfitting. Maximum tree depth was varied to investigate the relationship between model complexity and validation performance.

![Decision tree depth optimization](figures/decision_tree_optimization.png)

### Random forest — Hyperparameter optimization

Random forest performance was investigated by varying maximum tree depth, followed by a full grid search across maximum depth, minimum samples per leaf and number of trees.

The full random forest grid search achieved a mean validation ROC-AUC of 0.7483 with the following hyperparameters:

| Hyperparameter | Selected value |
|---|---:|
| max_depth | 7 |
| min_samples_leaf | 10 |
| n_estimators | 50 |

![Random forest depth optimization](figures/random_forest_optimization.png)

Although hyperparameter optimization improved random forest performance, it remained below that of feature-engineered logistic regression.

## Conclusion

Among the models evaluated, unregularized feature-engineered logistic regression provided the highest observed validation ROC-AUC. Incorporating a nonlinear feature that captures a known relationship in the simulated data improved classification and ranking performance without introducing substantial model complexity.

This project demonstrates the importance of exploratory data analysis, feature engineering, cross-validation and systematic model comparison before selecting more complex machine learning algorithms.

## Run locally

Install the dependencies and run the Python script:

```bash
python -m pip install -r requirements.txt
python protein_binder_prediction.py
```

Alternatively, open `protein_binder_prediction.ipynb` in Jupyter or Google Colab and execute the cells in order.

The full grid search evaluates 60 hyperparameter combinations across five folds, resulting in 300 cross-validation model fits, followed by a final refit. Execution can take several minutes depending on available computational resources.

The script displays figures rather than saving them. The included figures and CSV files are supporting outputs generated from an earlier formatted version of the same analysis.

## Repository contents

- `protein_binder_prediction.py` — Complete Python analysis script.
- `protein_binder_prediction.ipynb` — Jupyter notebook containing the analysis workflow.
- `requirements.txt` — Required Python packages.
- `figures/` — Supporting figures and model performance CSV files.
- `README.md` — Project objectives, methodology, results and limitations.

## Limitations

- The original learning code retains its simple correlation-pair ranking, which can miss strong negative correlations or mishandle ties. Its printed cross-validation log-loss signs are not fully consistent; the comparison table converts both training and validation scores to positive loss.
- Synthetic relationships are illustrative, not experimentally established. The simulation favors models capable of capturing its generating relationships.
- The test set was inspected during baseline evaluation; it is not a completely untouched external validation set.
- Cross-validation model selection can introduce optimistic estimates. No statistical significance or external generalization is claimed.
- Real protein datasets require attention to sequence similarity, target identity, experimental conditions and leakage-aware splits.

## Tools

Python, NumPy, pandas, SciPy, scikit-learn and Matplotlib.
