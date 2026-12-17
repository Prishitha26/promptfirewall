# PromptFirewall

A lightweight security firewall web app that checks prompts and PDF text for **prompt injection** and **jailbreak** attempts before they reach an AI model, and checks demo chatbot outputs to prevent fake secret leakage.

> **Honest Scope Note:** Similar security tools exist, and no static or lightweight ML detector can catch every attack. PromptFirewall is designed as an educational, explainable defense-in-depth prototype.

---

## Features

### Stage 1
* **Text Cleaner (`app/cleaner.py`):** Removes invisible/zero-width characters, folds Unicode lookalike letters (homoglyphs & fullwidth), collapses spaced-out letters (`i g n o r e`), and decodes readable Base64 payloads.
* **Hybrid Detector (`app/rules.py` + `app/ml_model.py`):** Combines weighted regex pattern rules with a `TfidfVectorizer` + `LogisticRegression` classifier trained strictly on `data/splits/train.csv`.
* **Risk Score & Explanations (`app/scorer.py`):** Produces a `0–100` risk score mapped to **Allow**, **Review**, and **Block** (tuned on `val.csv`) with plain-English reasons and top ML clues for every decision.
* **Privacy Masking & SQLite Logs (`app/masker.py`, `app/database.py`):** Redacts emails, phone numbers, API keys, and inline passwords before storing scan logs in SQLite.
* **FastAPI + Streamlit (`app/api.py`, `ui/streamlit_app.py`):** Prompt Check page and password-protected Admin Dashboard.
* **Evaluation (`scripts/evaluate.py`):** Measures Precision, Recall, F1, False Positive Rate, `tricky-safe` FPR, and speed vs. a keyword-only baseline on `data/splits/test.csv`.

### Stage 2
* **PDF Scanning (`app/pdf_reader.py`):** Extracts selectable PDF text with PyMuPDF (`POST /check-pdf` + Streamlit `PDF Scan` page) and treats extracted text as untrusted data.
* **Tamil & Tanglish Detection (`app/rules.py`, `data/raw/tamil_tanglish_prompts.csv`):** Detects Unicode Tamil and Romanized Tanglish override, jailbreak, and secret-extraction prompts.
* **Demo Chatbot + Output Leak Check (`app/chatbot.py`):** Simulates a chatbot holding a synthetic fake secret (`DEMO-FAKE-SECRET-9042`) and stops that secret from leaking in outgoing responses (`POST /chat`).

### Out of Scope
OCR for scanned/image-only PDFs, webpage scanning, multi-user roles, training a large language model from scratch, cloud deployment, browser extensions, and mobile apps.

---

## Setup & Run (Windows 11 PowerShell)

1. **Create & activate virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Create local `.env` from `.env.example`:**
   ```powershell
   Copy-Item .env.example .env
   ```
   *(Edit `.env` to set your local `PROMPTFIREWALL_ADMIN_PASSWORD`.)*
3. **Prepare data splits, train ML model, and tune on validation set (optional — already pre-run):**
   ```powershell
   .\venv\Scripts\python.exe -m scripts.prepare_data
   .\venv\Scripts\python.exe -m app.ml_model
   .\venv\Scripts\python.exe -m scripts.tune_thresholds
   ```
4. **Start Backend API (Terminal 1):**
   ```powershell
   .\venv\Scripts\python.exe -m uvicorn app.api:app --reload
   ```
5. **Start Streamlit UI (Terminal 2):**
   ```powershell
   .\venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## Testing & Evaluation

Run all unit and integration tests (note: use `python -m pytest` on Windows if `pytest.exe` is restricted by Application Control):
```powershell
.\venv\Scripts\python.exe -m pytest tests\ -v
```

Run final evaluation on `data/splits/test.csv`:
```powershell
.\venv\Scripts\python.exe -m scripts.evaluate
```
