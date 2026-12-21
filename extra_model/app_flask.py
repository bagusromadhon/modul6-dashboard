"""
Dashboard Flask untuk EXTRA MODEL (Modul 6 - Lab Assignment).

Beda dengan Streamlit: di sini UI (HTML/CSS/JS) kita bangun sendiri, dan
model juga diekspos sebagai REST API di /api/predict sehingga bisa dipakai
aplikasi lain, bukan cuma halaman web ini.

Jalankan:  python extra_model/app_flask.py   ->  http://127.0.0.1:5000
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
PIPELINE_PATH = MODEL_DIR / "wine_pipeline.pkl"
META_PATH = MODEL_DIR / "wine_meta.json"

app = Flask(__name__)

# Model & metadata di-load SEKALI saat server start (bukan tiap request),
# persis konsep "train once, save, load at serving time" di Modul 6.
_pipeline = None
_meta = None


def get_artifacts():
    global _pipeline, _meta
    if _pipeline is None:
        if not PIPELINE_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError(
                "Artefak belum ada. Jalankan dulu: python extra_model/train_extra_model.py"
            )
        _pipeline = joblib.load(PIPELINE_PATH)
        _meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return _pipeline, _meta


def predict_from_dict(raw: dict):
    """Validasi input -> DataFrame dengan urutan kolom training -> prediksi."""
    pipeline, meta = get_artifacts()
    features = meta["feature_names"]

    row, errors = {}, []
    for name in features:
        value = raw.get(name)
        if value is None or str(value).strip() == "":
            errors.append(f"'{name}' belum diisi")
            continue
        try:
            row[name] = float(value)
        except (TypeError, ValueError):
            errors.append(f"'{name}' harus berupa angka (diterima: {value!r})")
    if errors:
        return None, errors

    # Urutan kolom WAJIB sama dengan saat training, kalau tidak hasilnya salah.
    input_df = pd.DataFrame([row])[features]

    probs = pipeline.predict_proba(input_df)[0]
    pred_idx = int(np.argmax(probs))

    result = {
        "prediction": meta["class_names"][pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": {
            cls: round(float(p) * 100, 2) for cls, p in zip(meta["class_names"], probs)
        },
    }
    return result, None


@app.route("/", methods=["GET", "POST"])
def index():
    try:
        _, meta = get_artifacts()
    except FileNotFoundError as exc:
        return render_template("error.html", message=str(exc)), 503

    result, errors, submitted = None, None, {}
    if request.method == "POST":
        submitted = {name: request.form.get(name, "") for name in meta["feature_names"]}
        result, errors = predict_from_dict(submitted)

    top_importance = sorted(
        meta["feature_importances"].items(), key=lambda kv: kv[1], reverse=True
    )[:8]

    return render_template(
        "index.html",
        meta=meta,
        result=result,
        errors=errors,
        submitted=submitted,
        top_importance=top_importance,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST API: POST JSON berisi 13 fitur -> balas prediksi JSON."""
    payload = request.get_json(silent=True) or {}
    result, errors = predict_from_dict(payload)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400
    return jsonify({"ok": True, **result})


@app.route("/api/meta", methods=["GET"])
def api_meta():
    _, meta = get_artifacts()
    return jsonify(meta)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
