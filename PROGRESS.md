# PromptFirewall Progress

## Finished
- Step 1: Project structure, venv, requirements (`scikit-learn==1.8.0` pinned), .gitignore, .env.example, Git repo initialized, and all core packages verified.
- Step 2: Text cleaner (`app/cleaner.py`) and 6 unit tests (`tests/test_cleaner.py`) passing.
- Step 3: Labeled dataset (`data/raw/prompts_raw.csv`, 150 examples) and stratified `train`/`val`/`test` splits (`scripts/prepare_data.py`, `tests/test_prepare_data.py`) passing.
- Step 4: Keyword & pattern rules engine + baseline (`app/rules.py`) and 5 unit tests (`tests/test_rules.py`) passing.
- Step 5: Scikit-learn ML classifier (`app/ml_model.py`, TF-IDF + LogisticRegression trained on `train.csv`) and unit test (`tests/test_ml_model.py`) passing.
- Step 6: Risk scorer, plain-English explainer, and validation tuner (`app/scorer.py`, `scripts/tune_thresholds.py`, `models/scorer_config.json`) + 5 unit tests (`tests/test_scorer.py`) passing.
- Step 7: Privacy masker and SQLite history (`app/masker.py`, `app/database.py`) + 2 unit tests (`tests/test_storage.py`) passing.
- Step 8: FastAPI backend (`app/api.py`) + 2 unit/HTTP integration tests (`tests/test_api.py`) passing.
- Step 9: Streamlit web app & password-protected Admin Dashboard (`ui/streamlit_app.py`) + local `.env` created and verified with live Uvicorn + Streamlit health smoke test.
- Step 10: Final Stage 1 evaluation (`scripts/evaluate.py`, `models/stage1_eval_report.json`) on `test.csv` vs keyword-only baseline + `tests/test_evaluate.py` passing. **Stage 1 Complete!**
- Step 11: PDF scanning with PyMuPDF (`app/pdf_reader.py`, `POST /check-pdf` in `app/api.py`, `PDF Scan` tab in `ui/streamlit_app.py`) + 3 tests (`tests/test_pdf.py`) passing.
- Step 12: Tamil & Tanglish detection (`app/rules.py`, `data/raw/tamil_tanglish_prompts.csv`, updated `app/ml_model.py` Unicode tokenizer, retrained & re-tuned) + 3 tests (`tests/test_tamil_tanglish.py`) passing.
- Step 13: Demo chatbot with synthetic fake secret (`app/chatbot.py`, `POST /chat` in `app/api.py`, `Demo Chatbot` tab in `ui/streamlit_app.py`) + 2 tests (`tests/test_chatbot.py`) passing.
- Step 14: Output leak check (`check_output_for_leaks` in `app/chatbot.py`, integrated in `app/api.py` and `ui/streamlit_app.py`), `README.md` created, and all 32 tests (`tests/`) passing. **Stage 2 Complete!**

## Pending
- None (all Stage 1 & Stage 2 tasks complete).

## Known Problems
- `venv\Scripts\pytest.exe` is blocked by Windows Application Control; always run tests via `venv\Scripts\python.exe -m pytest`.
