# Deployment Guide: The Truth Ledger

This document outlines the procedures for deploying the Fake News Detection Flask web application to both local production environments and cloud platforms (such as Heroku and Render).

---

## 📋 Cloud Slug Limit & Resource Note

Before selecting a deployment route, consider resource requirements:
* **The Champion (Random Forest)**: The Scikit-Learn model binary (`models/model.pkl`) and TF-IDF vectorizer (`models/vectorizer.pkl`) occupy **less than 20MB** combined. They load instantly, consume negligible memory, and run seamlessly on free or basic cloud tiers.
* **The Neural Correspondent (RoBERTa)**: PyTorch and HuggingFace Transformers, together with the `model.safetensors` weight package (498MB), exceed typical PaaS free-tier slug boundaries (e.g., Heroku's 500MB cap).
* **Recommendation**: For standard cloud hosting, use the **Random Forest** backend. If deep learning is required, host the model weights on HuggingFace Hub or AWS S3 and stream them on start, or deploy via containerization (Docker) on Railway or Render's larger instances.

---

## 🛠️ Option A: Cloud Deployment on Heroku

Heroku parses the `Procfile` and `runtime.txt` to spin up a web container.

### 1. Prerequisites
- Download and install the [Heroku CLI](https://devcenter.heroku.com/articles/heroku-cli).
- Initialize git in your repository (if not already done):
  ```bash
  git init
  git add .
  git commit -m "Initial commit for The Truth Ledger"
  ```

### 2. Create the Application
Log in to your account and provision a dyno:
```bash
heroku login
heroku create truth-ledger-app
```

### 3. Deploy
Push the branch to Heroku's remote server:
```bash
git push heroku main
```

### 4. Verify
Open the application URL:
```bash
heroku open
```

---

## 🌐 Option B: Cloud Deployment on Render

Render offers direct connection to GitHub repositories for automatic builds.

### 1. Configure Web Service
Create a new **Web Service** on Render and connect your repository.

### 2. Build Configurations
Set the following parameters during creation:
* **Runtime**: `Python`
* **Build Command**:
  ```bash
  pip install -U pip && pip install -r requirements.txt
  ```
* **Start Command**:
  ```bash
  gunicorn --chdir "web app" app:app
  ```

### 3. Deploy & Monitor
- Render will pull code changes, compile dependencies, and expose a secure URL (`https://truth-ledger-app.onrender.com`).
- View logs directly inside the Render dashboard to confirm the Flask server binds correctly.

---

## 💻 Option C: Local Production Server

To run a production-grade server locally instead of the default Flask development server, use **Gunicorn**:

1. **Install Gunicorn** (already listed in `requirements.txt`):
   ```bash
   pip install gunicorn
   ```

2. **Launch with Multiple Workers**:
   Change directory or use `--chdir` to point to the web app folder:
   ```bash
   gunicorn --chdir "web app" -w 4 -b 127.0.0.1:5000 app:app
   ```
   * `-w 4` provisions 4 worker processes to handle concurrent connections.
   * `-b 127.0.0.1:5000` binds to port 5000.
