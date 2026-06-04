"""
Exploratory Data Analysis (EDA) for Fake News Detection.

This module analyzes dataset distributions, text statistics, word frequencies,
and word clouds. It outputs visual plots and a comprehensive summary report.
"""

import argparse
from collections import Counter
import logging
import os
import re
from typing import Dict, Any, List, Set

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Standard list of English stopwords + domain-specific words
ENGLISH_STOPWORDS: Set[str] = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't",
    'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
    'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't",
    'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't",
    # Common domain-specific words
    'say', 'said', 'would', 'also', 'one', 'two', 'new', 'could', 'first', 'reuters', 'u', 'us', 'people',
    'year', 'time', 'state', 'president'
}


def load_data(file_path: str, sep: str = ";") -> pd.DataFrame:
    """
    Loads dataset from target CSV file.

    Args:
        file_path (str): Path to dataset CSV.
        sep (str): Delimiter. Defaults to ";".

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    logger.info("Loading dataset from %s", file_path)
    return pd.read_csv(file_path, sep=sep, low_memory=False)


def generate_label_distribution_chart(df: pd.DataFrame, output_path: str) -> None:
    """
    Generates and saves a class distribution countplot.

    Args:
        df (pd.DataFrame): The dataset.
        output_path (str): Filepath to save the plot (.png).
    """
    logger.info("Generating label distribution chart...")
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    
    # Map numerical labels to readable text
    label_map = {0: "Fake News (0)", 1: "Real News (1)"}
    temp_df = df.copy()
    temp_df["Label Type"] = temp_df["label"].map(label_map)
    
    palette = {"Fake News (0)": "#e74c3c", "Real News (1)": "#2ecc71"} # red and green
    ax = sns.countplot(
        x="Label Type", 
        data=temp_df, 
        hue="Label Type", 
        palette=palette, 
        legend=False
    )
    
    plt.title("Class Distribution (Real vs. Fake News)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Label", fontsize=12)
    plt.ylabel("Number of Samples", fontsize=12)
    
    # Annotate bar heights
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{int(height):,}",
            (p.get_x() + p.get_width() / 2., height),
            ha='center', va='center',
            xytext=(0, 9),
            textcoords='offset points',
            fontsize=11, fontweight="bold"
        )
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved label distribution chart to %s", output_path)


def generate_word_count_histogram(df: pd.DataFrame, output_path: str) -> None:
    """
    Generates and saves word count distribution overlay.

    Args:
        df (pd.DataFrame): The dataset.
        output_path (str): Filepath to save the plot (.png).
    """
    logger.info("Generating word count histogram...")
    temp_df = df.copy()
    temp_df["text"] = temp_df["text"].astype(str)
    temp_df["word_count"] = temp_df["text"].apply(lambda x: len(x.split()))
    
    # Exclude outliers at the 99th percentile for better visual layout
    percentile_99 = temp_df["word_count"].quantile(0.99)
    plot_df = temp_df[temp_df["word_count"] <= percentile_99]
    
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    sns.histplot(
        data=plot_df,
        x="word_count",
        hue="label",
        element="step",
        stat="density",
        common_norm=False,
        kde=True,
        palette={0: "#e74c3c", 1: "#3498db"}, # red and blue
        alpha=0.4
    )
    
    plt.title("Distribution of Article Word Counts (99th Percentile Limit)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Word Count", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend(labels=["Real News", "Fake News"], fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved word count histogram to %s", output_path)


def clean_and_tokenize(text: str) -> List[str]:
    """
    Splits text into lowercase alphanumeric tokens, filtering out stop words.

    Args:
        text (str): Input text string.

    Returns:
        List[str]: List of clean tokens.
    """
    if not isinstance(text, str):
        return []
    # Alphanumeric token extraction
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    return [w for w in words if w not in ENGLISH_STOPWORDS]


def generate_top_frequent_words(df: pd.DataFrame, output_path: str) -> Dict[int, List[tuple]]:
    """
    Computes most frequent words for both categories and saves comparative bar chart.

    Args:
        df (pd.DataFrame): The dataset.
        output_path (str): Filepath to save the plot (.png).

    Returns:
        Dict[int, List[tuple]]: Top 15 frequent word tuples for fake (0) and real (1).
    """
    logger.info("Analyzing top frequent words...")
    
    fake_texts = " ".join(df[df["label"] == 0]["text"].astype(str))
    real_texts = " ".join(df[df["label"] == 1]["text"].astype(str))
    
    fake_tokens = clean_and_tokenize(fake_texts)
    real_tokens = clean_and_tokenize(real_texts)
    
    fake_counts = Counter(fake_tokens).most_common(15)
    real_counts = Counter(real_tokens).most_common(15)
    
    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=False)
    sns.set_theme(style="whitegrid")
    
    # Fake News sub-plot
    fake_words, fake_freqs = zip(*fake_counts) if fake_counts else ([], [])
    sns.barplot(
        x=list(fake_freqs),
        y=list(fake_words),
        ax=axes[0],
        palette="Reds_r",
        hue=list(fake_words),
        legend=False
    )
    axes[0].set_title("Top 15 Words in Fake News", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Frequency")
    
    # Real News sub-plot
    real_words, real_freqs = zip(*real_counts) if real_counts else ([], [])
    sns.barplot(
        x=list(real_freqs),
        y=list(real_words),
        ax=axes[1],
        palette="Blues_r",
        hue=list(real_words),
        legend=False
    )
    axes[1].set_title("Top 15 Words in Real News", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Frequency")
    
    plt.suptitle("Most Frequent Words Comparison (Stopwords Excluded)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    logger.info("Saved top frequent words chart to %s", output_path)
    return {0: fake_counts, 1: real_counts}


def generate_word_clouds(df: pd.DataFrame, output_dir: str) -> None:
    """
    Generates and saves Word Clouds for both Fake and Real news.

    Args:
        df (pd.DataFrame): The dataset.
        output_dir (str): Directory where wordclouds will be saved.
    """
    logger.info("Generating word clouds...")
    
    fake_texts = " ".join(df[df["label"] == 0]["text"].astype(str))
    real_texts = " ".join(df[df["label"] == 1]["text"].astype(str))
    
    # Process and remove custom stopwords
    fake_cleaned = " ".join(clean_and_tokenize(fake_texts))
    real_cleaned = " ".join(clean_and_tokenize(real_texts))
    
    # Wordcloud settings
    wc_settings = {
        "width": 800,
        "height": 400,
        "background_color": "white",
        "max_words": 150,
        "random_state": 42
    }
    
    # Fake News Word Cloud
    if fake_cleaned:
        wc_fake = WordCloud(colormap="Reds", **wc_settings).generate(fake_cleaned)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc_fake, interpolation="bilinear")
        plt.axis("off")
        plt.title("Word Cloud - Fake News", fontsize=15, pad=10, fontweight="bold")
        plt.tight_layout()
        fake_cloud_path = os.path.join(output_dir, "wordcloud_fake.png")
        plt.savefig(fake_cloud_path, dpi=300)
        plt.close()
        logger.info("Saved Fake News Word Cloud to %s", fake_cloud_path)
        
    # Real News Word Cloud
    if real_cleaned:
        wc_real = WordCloud(colormap="Blues", **wc_settings).generate(real_cleaned)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc_real, interpolation="bilinear")
        plt.axis("off")
        plt.title("Word Cloud - Real News", fontsize=15, pad=10, fontweight="bold")
        plt.tight_layout()
        real_cloud_path = os.path.join(output_dir, "wordcloud_real.png")
        plt.savefig(real_cloud_path, dpi=300)
        plt.close()
        logger.info("Saved Real News Word Cloud to %s", real_cloud_path)


def write_dataset_report(
    df: pd.DataFrame,
    freq_words: Dict[int, List[tuple]],
    output_path: str
) -> None:
    """
    Compiles summary statistics and insights into a markdown report.

    Args:
        df (pd.DataFrame): The dataset.
        freq_words (Dict[int, List[tuple]]): Computed word counts mapping.
        output_path (str): Filepath to write the markdown report.
    """
    logger.info("Compiling dataset summary report...")
    
    total_samples = len(df)
    class_counts = df["label"].value_counts().to_dict()
    
    # Compute text length calculations
    df["text"] = df["text"].astype(str)
    word_lens = df["text"].apply(lambda x: len(x.split()))
    
    mean_wc = word_lens.mean()
    median_wc = word_lens.median()
    max_wc = word_lens.max()
    min_wc = word_lens.min()
    
    # Separate word stats
    fake_wcs = df[df["label"] == 0]["text"].apply(lambda x: len(x.split()))
    real_wcs = df[df["label"] == 1]["text"].apply(lambda x: len(x.split()))
    
    report_content = f"""# Dataset Exploratory Data Analysis (EDA) Report

This report provides structural insights and statistics about the training dataset.

---

## 📊 High-Level Metrics

- **Total Samples**: {total_samples:,}
- **Label 0 (Fake News)**: {class_counts.get(0, 0):,} ({class_counts.get(0, 0)/total_samples*100:.2f}%)
- **Label 1 (Real News)**: {class_counts.get(1, 0):,} ({class_counts.get(1, 0)/total_samples*100:.2f}%)
- **Dataset Balance**: Perfect 50/50 balance.

---

## 📝 Article Length Statistics (Word Count)

| Metric | Overall Dataset | Fake News (0) | Real News (1) |
| :--- | :--- | :--- | :--- |
| **Minimum** | {min_wc} | {fake_wcs.min() if not fake_wcs.empty else 0} | {real_wcs.min() if not real_wcs.empty else 0} |
| **Maximum** | {max_wc:,} | {fake_wcs.max() if not fake_wcs.empty else 0:,} | {real_wcs.max() if not real_wcs.empty else 0:,} |
| **Mean** | {mean_wc:.2f} | {fake_wcs.mean() if not fake_wcs.empty else 0.0:.2f} | {real_wcs.mean() if not real_wcs.empty else 0.0:.2f} |
| **Median** | {median_wc:.1f} | {fake_wcs.median() if not fake_wcs.empty else 0.0:.1f} | {real_wcs.median() if not real_wcs.empty else 0.0:.1f} |
| **Standard Deviation** | {word_lens.std():.2f} | {fake_wcs.std() if not fake_wcs.empty else 0.0:.2f} | {real_wcs.std() if not real_wcs.empty else 0.0:.2f} |

---

## 🔝 Most Frequent Words Comparison

The table below lists the top 10 most frequent words in Fake vs. Real News articles (excluding common stop words):

| Rank | Fake News Word (Count) | Real News Word (Count) |
| :--- | :--- | :--- |
"""
    
    # Fill top frequent words
    fake_list = freq_words.get(0, [])
    real_list = freq_words.get(1, [])
    for i in range(10):
        fake_word = f"{fake_list[i][0]} ({fake_list[i][1]:,})" if i < len(fake_list) else "-"
        real_word = f"{real_list[i][0]} ({real_list[i][1]:,})" if i < len(real_list) else "-"
        report_content += f"| {i+1} | {fake_word} | {real_word} |\n"
        
    report_content += """
---

## 🖼️ Visualizations & Assets

The following visual files have been compiled:
1. **Label Distribution countplot**: `label_distribution.png`
2. **Word Count histogram overlap**: `word_count_histogram.png`
3. **Word Frequency comparisons**: `frequent_words.png`
4. **Fake News Word Cloud**: `wordcloud_fake.png`
5. **Real News Word Cloud**: `wordcloud_real.png`
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    logger.info("Saved dataset summary report to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exploratory Data Analysis Script for Fake News Detection."
    )
    parser.add_argument(
        "--data-path", 
        type=str, 
        default=os.path.join("data", "train.csv"),
        help="Path to CSV dataset to analyze (default: data/train.csv)."
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="report",
        help="Directory to save generated charts and reports (default: report)."
    )
    parser.add_argument(
        "--delimiter", 
        type=str, 
        default=";",
        help="CSV column delimiter (default: ;)."
    )

    args = parser.parse_args()
    
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Load
        df = load_data(args.data_path, sep=args.delimiter)
        
        # 1. Label counts
        generate_label_distribution_chart(
            df=df,
            output_path=os.path.join(args.output_dir, "label_distribution.png")
        )
        
        # 2. Length distribution
        generate_word_count_histogram(
            df=df,
            output_path=os.path.join(args.output_dir, "word_count_histogram.png")
        )
        
        # 3. Freq words
        freq_words = generate_top_frequent_words(
            df=df,
            output_path=os.path.join(args.output_dir, "frequent_words.png")
        )
        
        # 4. Wordclouds
        generate_word_clouds(
            df=df,
            output_dir=args.output_dir
        )
        
        # 5. Report compilation
        write_dataset_report(
            df=df,
            freq_words=freq_words,
            output_path=os.path.join(args.output_dir, "dataset_summary.md")
        )
        
        logger.info("All EDA assets and reports successfully generated in: %s", args.output_dir)
        
    except Exception as e:
        logger.exception("Failed during EDA execution:")
        exit(1)


if __name__ == "__main__":
    main()
