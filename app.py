# app.py
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
import os
import json

app = FastAPI()

# serve static folder (opsional)
if not os.path.exists('static'):
    os.makedirs('static')
app.mount('/static', StaticFiles(directory='static'), name='static')

# paths (samakan dengan training)
ARTIFACT_DIR = "model_artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, 'xgb_stunting_model.joblib')
LABEL_MAP_PATH = os.path.join(ARTIFACT_DIR, 'label_mapping.json')
EXPECTED_COLS_PATH = os.path.join(ARTIFACT_DIR, 'expected_columns.json')

# global
model = None
label_categories = None
expected_columns = None

@app.on_event('startup')
def load_artifacts():
    global model, label_categories, expected_columns
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found: {MODEL_PATH}. Jalankan training script dulu.")
    model = joblib.load(MODEL_PATH)

    if os.path.exists(LABEL_MAP_PATH):
        with open(LABEL_MAP_PATH, 'r', encoding='utf-8') as f:
            label_categories = json.load(f)
    else:
        label_categories = None

    if os.path.exists(EXPECTED_COLS_PATH):
        with open(EXPECTED_COLS_PATH, 'r', encoding='utf-8') as f:
            expected_columns = json.load(f)
    else:
        expected_columns = None

    print("Model dan artifacts berhasil diload.")
    print("Expected input columns:", expected_columns)
    print("Label categories:", label_categories)

@app.get('/', response_class=HTMLResponse)
def index():
    # Simple static page if ada
    html_path = os.path.join('static', 'index.html')
    if os.path.exists(html_path):
        return HTMLResponse(content=open(html_path, 'r', encoding='utf-8').read())
    return HTMLResponse("<h3>API Stunting - FastAPI</h3><p>POST /predict dengan JSON input</p>")

@app.post('/predict')
async def predict(request: Request):
    """
    Expects JSON containing at least:
    - umur (or "Umur (bulan)")
    - tinggi (or "Tinggi Badan (cm)")
    - jenis_kelamin (or "Jenis Kelamin")  -> string 'laki-laki'/'perempuan' OR other variants

    The API will build a row following expected_columns saved during training.
    """
    data = await request.json()
    # build row dict matching expected raw input columns saved during training
    row = {}

    # Helper: try to read common aliases
    umur = data.get('umur') if data.get('umur') is not None else data.get('Umur (bulan)') if data.get('Umur (bulan)') is not None else data.get('age_months')
    tinggi = data.get('tinggi') if data.get('tinggi') is not None else data.get('Tinggi Badan (cm)') if data.get('Tinggi Badan (cm)') is not None else data.get('height_cm')
    jk = data.get('Jenis Kelamin') or data.get('jenis_kelamin') or data.get('gender') or data.get('kelamin')

    # If expected_columns known, fill from that order; otherwise, use best-effort keys
    if expected_columns:
        for col in expected_columns:
            # handle common columns
            if col.lower() in ['umur (bulan)', 'umur', 'age_months']:
                row[col] = umur if umur is not None else data.get(col)
            elif col.lower() in ['tinggi badan (cm)', 'tinggi badan', 'tinggi', 'height_cm']:
                row[col] = tinggi if tinggi is not None else data.get(col)
            elif col.lower() in ['jenis kelamin', 'gender', 'kelamin']:
                # keep original gender string — model pipeline's OneHotEncoder expects this form
                row[col] = jk if jk is not None else data.get(col)
            else:
                # fallback: try to pull value from data by same key
                row[col] = data.get(col, None)
    else:
        # best effort
        row['Umur (bulan)'] = umur
        row['Tinggi Badan (cm)'] = tinggi
        row['Jenis Kelamin'] = jk

    # Build DataFrame
    df = pd.DataFrame([row])

    # Ensure all expected columns are present (fill missing with NaN -> pipeline's imputer will handle)
    if expected_columns:
        for c in expected_columns:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[expected_columns]

    # Predict using loaded pipeline (pipeline expects raw columns as during training)
    try:
        preds = model.predict(df)
        proba = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df).tolist()
    except Exception as e:
        return JSONResponse({
            "status": "Error",
            "deskripsi": f"Gagal memproses: {str(e)}"
        }, status_code=500)

    pred_num = int(preds[0]) if hasattr(preds, '__len__') else int(preds)
    if label_categories:
        pred_label = label_categories[pred_num] if 0 <= pred_num < len(label_categories) else str(pred_num)
    else:
        pred_label = str(pred_num)

    confidence = None
    if proba and isinstance(proba, list):
        try:
            confidence = max(proba[0]) * 100  # best class confidence
        except Exception:
            confidence = None

    # rekomendasi sederhana
    rekom = ""
    if str(pred_label).lower().startswith("stunt") or str(pred_label).lower() in ["stunted", "stunting", "severely stunted"]:
        rekom = "Tinggi badan di bawah standar. Konsultasikan dengan dokter anak dan ahli gizi untuk evaluasi lebih lanjut dan rencana intervensi gizi."
    elif str(pred_label).lower() in ["normal", "sehat"]:
        rekom = "Status gizi balita normal. Tetap pantau pertumbuhan dan asupan gizi secara berkala."
    else:
        rekom = "Perhatikan pertumbuhan balita dan konsultasikan jika ada keluhan atau kekhawatiran."

    # data input for display
    jk_display = str(df.iloc[0].get('Jenis Kelamin') or df.iloc[0].get('gender') or "").capitalize()
    umur_display = df.iloc[0].get('Umur (bulan)') if 'Umur (bulan)' in df.columns else df.iloc[0].get(expected_columns[0], "-")
    tinggi_display = df.iloc[0].get('Tinggi Badan (cm)') if 'Tinggi Badan (cm)' in df.columns else df.iloc[0].get(expected_columns[1], "-")

    conf_text = f"{confidence:.2f}%" if (confidence is not None) else "N/A"

    # Ensure all values are native Python types for JSON serialization
    def to_native(val):
        import numpy as np
        if isinstance(val, (np.integer, np.int32, np.int64)):
            return int(val)
        if isinstance(val, (np.floating, np.float32, np.float64)):
            return float(val)
        return val

    # Parse confidence as float percentage for easier frontend use
    conf_percent = None
    try:
        conf_percent = float(conf_text.replace('%','')) if conf_text and conf_text != "N/A" else None
    except Exception:
        conf_percent = None

    return JSONResponse({
        "status": str(pred_label),
        "deskripsi": str(rekom),
        "confidence": conf_percent,  # float percentage, e.g. 92.34
        "confidence_text": str(conf_text),  # original string, e.g. "92.34%"
        "input": {
            "jenis_kelamin": str(jk_display),
            "umur": to_native(umur_display),
            "tinggi": to_native(tinggi_display)
        },
        "tinggi": to_native(tinggi_display)  # duplicate for direct access
    })
