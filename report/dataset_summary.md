# Dataset Exploratory Data Analysis (EDA) Report

This report provides structural insights and statistics about the training dataset.

---

## 📊 High-Level Metrics

- **Total Samples**: 36,532
- **Label 0 (Fake News)**: 18,266 (50.00%)
- **Label 1 (Real News)**: 18,266 (50.00%)
- **Dataset Balance**: Perfect 50/50 balance.

---

## 📝 Article Length Statistics (Word Count)

| Metric | Overall Dataset | Fake News (0) | Real News (1) |
| :--- | :--- | :--- | :--- |
| **Minimum** | 4 | 4 | 21 |
| **Maximum** | 4,864 | 4,864 | 2,368 |
| **Mean** | 241.62 | 249.16 | 234.08 |
| **Median** | 213.0 | 210.0 | 218.0 |
| **Standard Deviation** | 200.19 | 234.38 | 158.46 |

---

## 🔝 Most Frequent Words Comparison

The table below lists the top 10 most frequent words in Fake vs. Real News articles (excluding common stop words):

| Rank | Fake News Word (Count) | Real News Word (Count) |
| :--- | :--- | :--- |
| 1 | trump (66,342) | trump (51,192) |
| 2 | go (19,832) | republican (18,147) |
| 3 | make (19,446) | government (16,953) |
| 4 | get (17,182) | house (15,773) |
| 5 | obama (16,440) | party (13,108) |
| 6 | clinton (15,876) | official (12,829) |
| 7 | like (15,107) | tell (12,436) |
| 8 | take (14,635) | make (12,393) |
| 9 | donald (14,464) | election (12,294) |
| 10 | video (13,218) | country (12,053) |

---

## 🖼️ Visualizations & Assets

The following visual files have been compiled:
1. **Label Distribution countplot**: `label_distribution.png`
2. **Word Count histogram overlap**: `word_count_histogram.png`
3. **Word Frequency comparisons**: `frequent_words.png`
4. **Fake News Word Cloud**: `wordcloud_fake.png`
5. **Real News Word Cloud**: `wordcloud_real.png`
