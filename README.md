Deteksi Stunting Balita - XGBoost

Quick start

1. Create a virtual environment (recommended) and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

2. Run the script:

```powershell
python stunting_xgboost.py
```

Notes

- The script auto-detects the target column (prefers `Status Gizi`).
- It will attempt to install xgboost automatically if missing.
- For large datasets consider reducing GridSearchCV parameter grid or cv folds.

API / Web demo

After you run training and the model file `xgb_stunting_model.joblib` exists, start the API server:

```powershell
# from project root
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/ to access the simple demo UI.
