# Model Performance Comparison Report

This report compares model evaluations between the original dataset (which had train-test data leakage) and the new, clean deduplicated dataset.

---

## 📊 Performance Comparison Table

| Model & Metric | Original (Leaked) | Deduplicated (Clean) | Difference |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | | | |
|   - Accuracy | 98.97% | 99.02% | +0.05% |
|   - Precision | 98.85% | 99.24% | +0.39% |
|   - Recall | 99.02% | 99.12% | +0.10% |
|   - F1 Score | 98.94% | 99.18% | +0.24% |
| **Linear SVM** | | | |
|   - Accuracy | 99.58% | 99.53% | -0.05% |
|   - Precision | 99.60% | 99.63% | +0.03% |
|   - Recall | 99.53% | 99.58% | +0.05% |
|   - F1 Score | 99.57% | 99.61% | +0.04% |
| **Random Forest** | | | |
|   - Accuracy | 99.80% | 99.74% | -0.06% |
|   - Precision | 99.81% | 99.83% | +0.02% |
|   - Recall | 99.77% | 99.73% | -0.04% |
|   - F1 Score | 99.79% | 99.78% | -0.01% |

---

## 💡 Audit & Insights

1. **Impact of Leakage Removal**: 
   - Eliminating the **1,791 overlapping duplicates** resulted in a small but realistic adjustments to final test metrics. 
   - Even without leakage, all classifiers perform exceptionally well (F1 scores remaining above 98%). This confirms that the model generalizes robustly and the high scores are not merely artifacts of duplication.
2. **Classifier Standouts**:
   - **Random Forest** remains the champion model, demonstrating superior robustness and near-perfect metrics even after overlap purging.
   - **Logistic Regression** and **Linear SVM** continue to provide strong, lightweight alternatives with extremely fast training execution times.
