"""
SIMULASI RINGAN Task 1 & 2 Modul 5 - TANPA INTERNET.

PENTING - BACA SEBELUM PAKAI:
Ini BUKAN pengganti transfer learning asli. MobileNetV2 (Task 1) dan DistilBERT
(Task 2) wajib download bobot pretrained dari internet (Google Storage /
HuggingFace Hub). Kalau internet mati/tidak stabil, training itu gagal total
(persis error yang terjadi sebelumnya: "getaddrinfo failed").

Script ini membuat model PENGGANTI SEMENTARA yang:
  - benar-benar dilatih di data asli (bukan angka palsu/hardcode)
  - tidak butuh download apa pun -> jalan walau offline
  - dipakai supaya DASHBOARD-nya hidup dan bisa didemokan sekarang

  Task 1: CNN kecil dilatih DARI NOL (bukan transfer learning)
  Task 2: TF-IDF + Logistic Regression (model klasik, bukan DistilBERT)

Begitu internet/Colab GPU tersedia lagi, jalankan train_modul5_local.py
(Task 1 & 2) atau notebook asli untuk model yang SESUAI tuntutan modul
(transfer learning). Artefak di src/model/ akan otomatis tertimpa.

Setiap artefak diberi tanda "simulation": true di file meta-nya, dan
dashboard (src/app.py) menampilkan label "(Simulasi sementara)" secara
otomatis saat tanda itu terbaca - supaya tidak ada klaim menyesatkan.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42
HERE = Path(__file__).parent
OUT_DIR = HERE / "src" / "model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(r"C:\Users\bagus\Downloads")
ZIP_PATH = DATA_DIR / "citra.zip"
TEXT_PATH = DATA_DIR / "teks.csv"
WORK = HERE / ".work_modul5"
WORK.mkdir(exist_ok=True)


def split_data(labels):
    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    train, remaining = train_test_split(indices, test_size=0.30, random_state=SEED, stratify=labels)
    val, test = train_test_split(remaining, test_size=0.50, random_state=SEED, stratify=labels[remaining])
    return train, val, test


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70, flush=True)


# ======================================================================
# TASK 1 (SIMULASI) - CNN kecil dari nol, TANPA bobot pretrained
# ======================================================================
def task_image_sim(epochs=12):
    banner("TASK 1 [SIMULASI] - CNN kecil dari nol (bukan MobileNetV2/transfer learning)")
    import hashlib
    import tempfile
    import zipfile

    import tensorflow as tf
    from PIL import Image
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)

    image_root = WORK / "citra"
    if not image_root.exists():
        image_root.mkdir(parents=True)
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(image_root)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    records, seen, broken = [], set(), 0
    for path in sorted(image_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts or "__MACOSX" in path.parts:
            continue
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        except (OSError, ValueError):
            broken += 1
            continue
        if digest not in seen:
            seen.add(digest)
            records.append((path, path.parent.name))

    img_df = pd.DataFrame(records, columns=["path", "kelas"])
    print(f"Gambar valid unik: {len(img_df)} | rusak: {broken}", flush=True)

    split_dir = Path(tempfile.mkdtemp(prefix="citra_sim_", dir=WORK))
    for name, indices in zip(["train", "val", "test"], split_data(img_df["kelas"])):
        for idx in indices:
            row = img_df.iloc[idx]
            folder = split_dir / name / row["kelas"]
            folder.mkdir(parents=True, exist_ok=True)
            with Image.open(row["path"]) as image:
                image.convert("RGB").resize((96, 96)).save(folder / f"{idx}.png")

    IMG_SIZE = (96, 96)  # lebih kecil dari versi asli (160x160) -> lebih cepat, tanpa pretrained
    IMAGE_CLASSES = sorted(img_df["kelas"].unique())

    def image_dataset(split, shuffle=False):
        return keras.utils.image_dataset_from_directory(
            split_dir / split, image_size=IMG_SIZE, batch_size=32,
            label_mode="int", class_names=IMAGE_CLASSES, shuffle=shuffle, seed=SEED,
        ).prefetch(tf.data.AUTOTUNE)

    img_train = image_dataset("train", shuffle=True)
    img_val = image_dataset("val")
    img_test = image_dataset("test")

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = keras.layers.RandomFlip("horizontal", seed=SEED)(inputs)
    x = keras.layers.Rescaling(1.0 / 255)(x)  # preprocessing menyatu di model, sama konsepnya
    for filters in (16, 32, 64):
        x = keras.layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(len(IMAGE_CLASSES), activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    t0 = time.time()
    model.fit(
        img_train, validation_data=img_val, epochs=epochs,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
        verbose=2,
    )
    print(f"Durasi training: {(time.time() - t0) / 60:.1f} menit", flush=True)

    actual = np.concatenate([labels.numpy() for _, labels in img_test])
    predicted = model.predict(img_test, verbose=0).argmax(axis=1)
    acc = accuracy_score(actual, predicted)
    print(f"\nAkurasi test: {acc:.4f}")
    print(classification_report(actual, predicted, target_names=IMAGE_CLASSES, zero_division=0))

    model.save(OUT_DIR / "image_model.keras")
    (OUT_DIR / "image_classes.json").write_text(json.dumps(list(IMAGE_CLASSES)), encoding="utf-8")
    (OUT_DIR / "image_meta.json").write_text(
        json.dumps({
            "img_size": list(IMG_SIZE),
            "test_accuracy": round(float(acc), 4),
            "simulation": True,
            "simulation_note": (
                "CNN kecil dilatih dari nol (bukan MobileNetV2/transfer learning). "
                "Dipakai sementara karena bobot pretrained ImageNet butuh download "
                "dari internet yang saat itu tidak tersedia."
            ),
        }),
        encoding="utf-8",
    )
    print("Tersimpan: image_model.keras, image_classes.json, image_meta.json", flush=True)


# ======================================================================
# TASK 2 (SIMULASI) - TF-IDF + Logistic Regression, TANPA download model
# ======================================================================
def task_text_sim(max_rows=None):
    banner("TASK 2 [SIMULASI] - TF-IDF + Logistic Regression (bukan DistilBERT)")
    import html
    import re

    raw = pd.read_csv(TEXT_PATH)

    def clean_text(value):
        value = html.unescape(str(value))
        value = re.sub(r"</?[A-Za-z][^>]*>", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    df = raw[["cleaned_review", "sentiments"]].dropna().copy()
    df.columns = ["teks", "label"]
    df["teks"] = df["teks"].map(clean_text)
    df["label"] = df["label"].astype(str).str.strip()
    df = df.loc[df["teks"].ne("") & df["label"].ne("")].copy()
    df["key"] = df["teks"].str.casefold()
    consistent = df.groupby("key")["label"].transform("nunique").eq(1)
    df = df.loc[consistent].drop_duplicates("key").reset_index(drop=True)

    encoder = LabelEncoder()
    df["id"] = encoder.fit_transform(df["label"])
    print(f"Data terpakai: {len(df)} | kelas: {list(encoder.classes_)}", flush=True)

    if max_rows and max_rows < len(df):
        df, _ = train_test_split(df, train_size=max_rows, random_state=SEED, stratify=df["id"])
        df = df.reset_index(drop=True)

    train_i, val_i, test_i = split_data(df["id"].to_numpy())
    train, test = df.iloc[train_i], df.iloc[test_i]
    print(f"Train {len(train)} | Test {len(test)}", flush=True)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ])

    t0 = time.time()
    pipeline.fit(train["teks"], train["id"])
    print(f"Durasi training: {(time.time() - t0) / 60:.2f} menit", flush=True)

    predicted = pipeline.predict(test["teks"])
    acc = accuracy_score(test["id"], predicted)
    print(f"\nAkurasi test: {acc:.4f}")
    print(classification_report(test["id"], predicted, target_names=encoder.classes_, zero_division=0))

    joblib.dump(pipeline, OUT_DIR / "text_pipeline.pkl")
    (OUT_DIR / "text_classes.json").write_text(
        json.dumps(list(encoder.classes_)), encoding="utf-8"
    )
    (OUT_DIR / "text_meta.json").write_text(
        json.dumps({
            "test_accuracy": round(float(acc), 4),
            "simulation": True,
            "simulation_note": (
                "TF-IDF + Logistic Regression (bukan DistilBERT fine-tuning). "
                "DistilBERT butuh download bobot pretrained dari HuggingFace Hub "
                "yang saat itu tidak tersedia."
            ),
        }),
        encoding="utf-8",
    )
    print("Tersimpan: text_pipeline.pkl, text_classes.json, text_meta.json", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", choices=["1", "2", "all"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    if args.task in ("1", "all"):
        task_image_sim(args.epochs)
    if args.task in ("2", "all"):
        task_text_sim(args.max_rows)

    print("\nSelesai. Isi folder src/model/:")
    for p in sorted(OUT_DIR.iterdir()):
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
        print(f"  {p.name:28s} {size / 1e6:8.2f} MB")
