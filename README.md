# The Truth Ledger: Fake News Detection Pipeline & Web Application

An end-to-end MLOps pipeline designed to preprocess, analyze, deduplicate, evaluate, and deploy machine learning models to detect article authenticity. This repository implements both traditional statistical classifiers (TF-IDF + Scikit-Learn) and a deep learning transformer (RoBERTa) served via a vintage 1920s newspaper web interface.

---

## 🗺️ Project Architecture

The system is structured as a modular MLOps workflow, starting from raw text data, executing cleaning and leakage sanitization, training candidate models, and serving predictions dynamically:

```mermaid
graph TD
    A[Raw Datasets: train.csv & test.csv] --> B[data_preprocessing.py: Text Cleaning]
    B --> C[deduplicate.py: Purge Duplicates & Cross-Split Leakage]
    C --> D1[Clean Train Set: 32,587 rows]
    C --> D2[Clean Test Set: 6,822 rows]
    
    D1 & D2 --> E[train.py: TF-IDF + Classifier Training]
    D1 & D2 --> F[train_roberta.py: CPU-Optimized Transformer Tuning]
    
    E --> G1[best_model_metrics.json]
    E --> G2[models/model.pkl & models/vectorizer.pkl]
    F --> H1[roberta_metrics.json]
    F --> H2[models/roberta_model/]
    
    G2 & H2 --> I[predict.py: Swappable Inference Interface]
    I --> J[web app/app.py: Flask Web Application]
```

---

## 📁 Project Directory Structure

```
fake_news_detection/
├── data/                                 # Datasets (Deduplicated CSV files)
│   ├── train_deduplicated.csv
│   └── test_deduplicated.csv
├── models/                               # Serialized Model Artifacts & Weights
│   ├── roberta_model/                    # Saved weights & config for RoBERTa
│   │   ├── config.json
│   │   └── model.safetensors
│   ├── model.pkl                         # Serialized Champion Random Forest
│   ├── vectorizer.pkl                    # Serialized TF-IDF Vectorizer
│   └── best_model_metrics.json           # Scikit-Learn training logs
├── report/                               # Reports, Logs, and Plot Assets
│   ├── screenshots/                      # Capture instructions folder
│   │   └── instructions.md
│   ├── classification_report.txt         # Scikit-Learn validation metrics
│   ├── classification_report_roberta.txt # RoBERTa validation metrics
│   ├── dataset_summary.md                # Initial EDA data summary
│   ├── deduplication_report.md           # Dataset duplication audit report
│   ├── evaluation_metrics.json           # Champion final scores
│   ├── roberta_metrics.json              # RoBERTa final scores
│   └── *.png                             # Performance & EDA chart files
├── src/                                  # Source Scripts
│   ├── data_preprocessing.py             # Raw text cleanser
│   ├── deduplicate.py                    # Cross-split leakage purge
│   ├── eda.py                            # Chart generator
│   ├── train.py                          # Traditional ML trainer
│   ├── train_roberta.py                  # CPU-safe Transformer tuner
│   ├── evaluate.py                       # Validation validator
│   └── predict.py                        # Runtime swappable interface
├── web app/                              # Flask Web Application
│   ├── static/                           # Stylesheets, JS, and UI Images
│   │   ├── css/
│   │   │   └── style.css
│   │   ├── images/                       # Copied visual charts for the UI
│   │   ├── js/
│   │   │   └── script.js
│   │   └── paper_texture.png             # UI Parchment background
│   ├── templates/                        # Jinja2 HTML Templates
│   │   ├── index.html
│   │   └── result.html
│   └── app.py                            # Flask server backend
├── .gitignore                            # Excluded caches & large weights
├── deployment_guide.md                   # Hosting guide (Render & Heroku)
├── Procfile                              # Gunicorn WSGI startup configuration
├── requirements.txt                      # Pinned Python package dependencies
├── runtime.txt                           # Heroku target python version
└── README.md                             # Main documentation
```

---

## 📊 Dataset Analysis

The news database was audited and cleaned to analyze linguistic traits and layout structures:
* **Label Balance**: The corpus displays a balanced distribution (50/50 split) between authentic press wires and fabricated drafts, preventing class-imbalance bias.
* **Length Analysis**: Article lengths vary significantly, with word counts analyzed via overlays to ensure models capture both short alerts and long features.
* **Linguistic Signatures**: Frequent vocabulary analyses show that authentic articles contain heavy nouns, numerical dates, and official names, while fabrications lean on emotional descriptors and generic nouns.

---

## 🧹 Leakage & Deduplication Audit

A strict dataset audit identified duplicate records that compromised evaluation splits:
* **Internal Duplicates**: Purged **3,945 duplicate records** from the training set and **241** from the test set.
* **Cross-Set Overlap (Data Leakage)**: Identified and expunged **1,791 overlapping articles** from the test set that had bled from the training set.
* **Post-Cleanse Totals**:
  * Pristine Training Set: **32,587 articles**
  * Pristine Testing Set: **6,822 articles**
  * Cross-set text overlap: Exactly **0.0%**

---

## 📈 Exploratory Data Analysis (EDA) Results

Visual analysis logs compiled during training are saved in the `report/` folder:
- `label_distribution.png`: Confirms equal division of authentic and fake news samples.
- `word_count_histogram.png`: Details character length overlaps and variations.
- `frequent_words.png`: Lists the top 15 vocabulary tokens in both categories.

---

## 🤖 Model Comparison

Traditional classifiers and a resource-optimized deep learning model (fine-tuned head with a frozen encoder) were evaluated against the sanitized splits:

| Investigative Bureau (Model) | Accuracy | Precision | Recall | F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 99.02% | 99.24% | 99.12% | 99.18% | 0.40 seconds |
| **Linear SVM** | 99.53% | 99.63% | 99.58% | 99.61% | 1.46 seconds |
| **Random Forest (Champion)** | **99.74%** | **99.83%** | **99.73%** | **99.78%** | **8.16 seconds** |
| **RoBERTa (Classification Head)** | 93.33% | 92.71% | 96.45% | 94.54% | 8.78 hours (CPU) |

---

## ⚖️ Random Forest vs. RoBERTa

### why Random Forest was Selected as Champion:
1. **Outstanding F1 Score**: Reached **99.78%**, outperforming RoBERTa (94.54% F1) on this specific vocabulary-driven classification task.
2. **Computational Superiority**: Trained in **8.16 seconds** compared to RoBERTa's **8.78 hours** on CPU (a **3,876x** speed increase).
3. **Inference Latency**: Serves responses in **<10ms**, whereas RoBERTa requires ~2-3 seconds per query on CPU.
4. **Low Resource Footprint**: Random Forest loads in less than **1 second** and runs within minimal RAM, whereas RoBERTa requires a **500MB** weight file loaded into memory, taking 1.5 minutes to initialize.

---

## 📸 Screenshots

To generate and organize documentation screenshots:
1. Refer to [instructions.md](report/screenshots/instructions.md) for capturing the homepage, verdict pages, model comparison, and research archives sections.
2. Save the final screenshots as `.png` images in the `report/screenshots/` folder.

---

## ⚙️ Installation

Set up the environment and dependencies:

1. **Clone the Repository**:
   ```bash
   git clone <repository_url>
   cd fake_news_detection
   ```

2. **Initialize Environment & Install Packages**:
   Make sure you have Python 3.10+ installed.
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure torch, transformers, datasets, scikit-learn, flask, and matplotlib are installed).*

---

## 🚀 Usage

Execute pipeline components using the command line:

### 1. Run Data Preprocessing
```bash
python src/data_preprocessing.py
```

### 2. Generate Exploratory Charts
```bash
python src/eda.py
```

### 3. Run Deduplication & Leakage Purge
```bash
python src/deduplicate.py
```

### 4. Train Scikit-Learn Classifiers
```bash
python src/train.py
```

### 5. Run CPU-Optimized RoBERTa Fine-Tuning
```bash
python src/train_roberta.py --epochs 1 --batch-size 4 --num-threads 2
```

### 6. Perform Champion Evaluation
```bash
python src/evaluate.py
```

### 7. Run CLI Inference
```bash
# Using the Champion Random Forest backend
python src/predict.py --model-type random_forest --text "Article body goes here..."

# Using the RoBERTa backend
python src/predict.py --model-type roberta --text "Article body goes here..."
```

### 8. Start the Web Application
Launch the Flask development server:
```bash
python "web app/app.py"
```
Navigate to `http://127.0.0.1:5000` to access the vintage newspaper-themed front page!

---

## 🌐 Deployment

For complete instructions on deploying the Flask app to the cloud:
1. Refer to [deployment_guide.md](deployment_guide.md) in the project root.
2. Follow instructions for Heroku (using the `Procfile` and `runtime.txt`) or Render (deploying with Gunicorn and Python web runtimes).
