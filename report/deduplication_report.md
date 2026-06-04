# Dataset Deduplication & Leakage Purge Report

This report analyzes data duplication and the corrective actions taken to resolve train-test leakage.

---

## 📊 Deduplication Statistics

### 1. Dataset Dimensions (Before vs. After)

| Dataset Split | Rows Before | Rows After | Absolute Removed | Label Distribution (After) |
| :--- | :---: | :---: | :---: | :--- |
| **Train Set** | 36,532 | 32,587 | 3,945 | Label 1: 54.82%, Label 0: 45.18% |
| **Test Set** | 8,854 | 6,822 | 2,032 | Label 1: 59.91%, Label 0: 40.09% |

### 2. Duplication Breakdown

- **Internal Training Duplicates Removed**: 3,945
- **Internal Testing Duplicates Removed**: 241
- **Cross-Set Train-Test Overlaps Purged**: **1,791** *(Removed from Test)*
- **Post-Cleaning Leakage Verify Count**: **0** *(Target: 0)*

---

## 💡 Insights & Analysis

1. **Leakage Elimination**: By cross-referencing article texts, we discovered that 1,791 unique articles in the test set were identical to articles inside the training split. This leakage has been successfully resolved by purging them from the test set.
2. **Internal Duplication**: Around 10.80% of the training set was redundant (exact text matches). Deduplicating this helps prevent bias during model fitting and reduces training resource usage.
3. **Class Distribution Impact**:
   - The training set balance remains extremely stable (Label 0: 45.18%, Label 1: 54.82%).
   - The test set is also well-balanced (Label 0: 40.09%, Label 1: 59.91%).

All cleaned datasets have been successfully saved.
