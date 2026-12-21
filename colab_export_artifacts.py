# ======================================================================
# CELL TAMBAHAN — Simpan semua model & preprocessor dari Modul 5
# Tempel cell ini di PALING BAWAH notebook MODUL 5 kamu (setelah cell 151),
# lalu jalankan. Variabel yang dipakai di bawah (img_model, IMAGE_CLASSES,
# text_model, tokenizer, text_encoder, tab_model, tab_preprocessing,
# tab_encoder, num_cols, cat_cols) semuanya sudah ada di notebook kamu,
# jadi tidak perlu training ulang apa pun.
# ======================================================================

import json
import shutil
from pathlib import Path

import joblib

EXPORT_DIR = Path("/content/model_export")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Task 1: Image (MobileNetV2, Keras) ----------
img_model.save(EXPORT_DIR / "image_model.keras")
with open(EXPORT_DIR / "image_classes.json", "w") as f:
    json.dump(list(IMAGE_CLASSES), f)
with open(EXPORT_DIR / "image_meta.json", "w") as f:
    json.dump({"img_size": list(IMG_SIZE)}, f)

# ---------- Task 2: Text (DistilBERT, PyTorch/HuggingFace) ----------
text_model.save_pretrained(EXPORT_DIR / "text_model")
tokenizer.save_pretrained(EXPORT_DIR / "text_model")
with open(EXPORT_DIR / "text_classes.json", "w") as f:
    json.dump(list(text_encoder.classes_), f)

# ---------- Task 3: Tabular (TabNet) ----------
joblib.dump(tab_preprocessing, EXPORT_DIR / "tab_preprocessing.pkl")
joblib.dump(tab_encoder, EXPORT_DIR / "tab_encoder.pkl")
# save_model menambahkan .zip otomatis -> jadi tabnet_model.zip
tab_model.save_model(str(EXPORT_DIR / "tabnet_model"))
with open(EXPORT_DIR / "tab_columns.json", "w") as f:
    json.dump(
        {
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "target": tab_target,
            # contoh nilai tiap kolom kategorikal, dipakai untuk bikin dropdown di Streamlit
            "cat_options": {
                col: sorted(tab_x[col].dropna().unique().tolist()) for col in cat_cols
            },
            "num_ranges": {
                col: [float(tab_x[col].min()), float(tab_x[col].max())]
                for col in num_cols
            },
        },
        f,
    )

# ---------- Kompres semuanya jadi satu file, lalu download ----------
shutil.make_archive("/content/model_export", "zip", EXPORT_DIR)

from google.colab import files
files.download("/content/model_export.zip")

print("Selesai! Download model_export.zip, lalu extract isinya ke folder:")
print("  modul6-dashboard/src/model/")
