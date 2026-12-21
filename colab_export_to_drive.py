# ======================================================================
# CELL EXPORT -> GOOGLE DRIVE  (versi ramah HP)
#
# Pakai ini kalau menjalankan notebook Modul 5 dari HP. Bedanya dengan
# colab_export_artifacts.py: hasilnya DISIMPAN KE GOOGLE DRIVE, bukan
# di-download ke perangkat. Jadi file 500 MB tidak masuk ke HP, dan nanti
# tinggal diambil dari Drive lewat laptop.
#
# Cara pakai:
#   1. Buka notebook Modul 5 di Colab (browser HP, mode desktop lebih enak).
#   2. Runtime -> Change runtime type -> GPU (T4). Penting: tanpa GPU lama sekali.
#   3. Upload citra.zip, teks.csv, tabular.csv  (atau mount dari Drive).
#   4. Runtime -> Run all. Tunggu sampai Task 1, 2, 3 selesai training.
#   5. Tempel cell ini di paling bawah, lalu jalankan.
# ======================================================================

import json
import shutil
from pathlib import Path

import joblib
from google.colab import drive

drive.mount("/content/drive")

EXPORT_DIR = Path("/content/model_export")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Task 1: Image (MobileNetV2, Keras) ----------
img_model.save(EXPORT_DIR / "image_model.keras")
(EXPORT_DIR / "image_classes.json").write_text(json.dumps(list(IMAGE_CLASSES)))
(EXPORT_DIR / "image_meta.json").write_text(json.dumps({"img_size": list(IMG_SIZE)}))

# ---------- Task 2: Text (DistilBERT) ----------
text_model.save_pretrained(EXPORT_DIR / "text_model")
tokenizer.save_pretrained(EXPORT_DIR / "text_model")
(EXPORT_DIR / "text_classes.json").write_text(json.dumps(list(text_encoder.classes_)))

# ---------- Task 3: Tabular (TabNet) ----------
joblib.dump(tab_preprocessing, EXPORT_DIR / "tab_preprocessing.pkl")
joblib.dump(tab_encoder, EXPORT_DIR / "tab_encoder.pkl")
tab_model.save_model(str(EXPORT_DIR / "tabnet_model"))  # otomatis jadi .zip
(EXPORT_DIR / "tab_columns.json").write_text(
    json.dumps(
        {
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "target": tab_target,
            "cat_options": {
                col: sorted(tab_x[col].dropna().unique().tolist()) for col in cat_cols
            },
            "num_ranges": {
                col: [float(tab_x[col].min()), float(tab_x[col].max())]
                for col in num_cols
            },
        }
    )
)

# ---------- Simpan ke Google Drive ----------
shutil.make_archive("/content/model_export", "zip", EXPORT_DIR)

TUJUAN = Path("/content/drive/MyDrive/modul6_model_export.zip")
shutil.copy("/content/model_export.zip", TUJUAN)

ukuran = TUJUAN.stat().st_size / 1e6
print(f"Selesai. Tersimpan di Google Drive: {TUJUAN}  ({ukuran:.0f} MB)")
print()
print("Nanti di laptop:")
print("  1. Download modul6_model_export.zip dari Google Drive")
print("  2. Extract isinya ke folder: modul6-dashboard/src/model/")
print("  3. pip install -r requirements-models.txt")
print("  4. streamlit run src/app.py")
