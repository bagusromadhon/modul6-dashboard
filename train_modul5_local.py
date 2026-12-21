"""
Training ULANG ketiga model Modul 5 SECARA LOKAL (tanpa Colab), lalu menyimpan
artefaknya langsung ke src/model/ sehingga dashboard Streamlit tab 1-3 hidup.

Mereplikasi notebook Modul 5 (arsitektur, split, hyperparameter yang sama):
  Task 1 - citra.zip   -> MobileNetV2 (frozen) + head, 160x160
  Task 2 - teks.csv    -> DistilBERT multilingual, fine-tuning penuh
  Task 3 - tabular.csv -> TabNet (pretraining self-supervised + fine-tuning)

Pakai:
  python train_modul5_local.py --task 1
  python train_modul5_local.py --task 3
  python train_modul5_local.py --task 2            # paling lama di CPU
  python train_modul5_local.py --task 2 --epochs 2 --max-rows 4000   # versi cepat
  python train_modul5_local.py --task all
"""

import argparse
import html
import json
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

SEED = 42
HERE = Path(__file__).parent
OUT_DIR = HERE / "src" / "model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset Modul 5 (default: folder Downloads)
DATA_DIR = Path(r"C:\Users\bagus\Downloads")
ZIP_PATH = DATA_DIR / "citra.zip"
TEXT_PATH = DATA_DIR / "teks.csv"
TAB_PATH = DATA_DIR / "tabular.csv"

WORK = HERE / ".work_modul5"
WORK.mkdir(exist_ok=True)


def split_data(labels):
    """Split 70/15/15 stratified - sama persis dengan helper di notebook."""
    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    train, remaining = train_test_split(
        indices, test_size=0.30, random_state=SEED, stratify=labels
    )
    val, test = train_test_split(
        remaining, test_size=0.50, random_state=SEED, stratify=labels[remaining]
    )
    return train, val, test


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70, flush=True)


# ======================================================================
# TASK 1 - IMAGE
# ======================================================================
def task_image(epochs, fast=False):
    banner("TASK 1 - KLASIFIKASI GAMBAR (MobileNetV2)")
    import hashlib

    import tensorflow as tf
    from PIL import Image
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)

    image_root = WORK / "citra"
    if not image_root.exists():
        print("Extract citra.zip ...", flush=True)
        image_root.mkdir(parents=True)
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(image_root)
    print("Folder citra:", image_root, flush=True)

    # --- Buang gambar rusak & duplikat (hash isi gambar), seperti di notebook ---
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
    print(img_df["kelas"].value_counts().to_dict(), flush=True)

    split_dir = Path(tempfile.mkdtemp(prefix="citra_split_", dir=WORK))
    for name, indices in zip(["train", "val", "test"], split_data(img_df["kelas"])):
        for idx in indices:
            row = img_df.iloc[idx]
            folder = split_dir / name / row["kelas"]
            folder.mkdir(parents=True, exist_ok=True)
            with Image.open(row["path"]) as image:
                image.convert("RGB").save(folder / f"{idx}.png")

    IMG_SIZE = (160, 160)
    IMAGE_CLASSES = sorted(img_df["kelas"].unique())

    def image_dataset(split, shuffle=False):
        return keras.utils.image_dataset_from_directory(
            split_dir / split,
            image_size=IMG_SIZE,
            batch_size=32,
            label_mode="int",
            class_names=IMAGE_CLASSES,
            shuffle=shuffle,
            seed=SEED,
        ).prefetch(tf.data.AUTOTUNE)

    img_train = image_dataset("train", shuffle=True)
    img_val = image_dataset("val")
    img_test = image_dataset("test")

    augmentation = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal", seed=SEED),
            keras.layers.RandomRotation(0.05, seed=SEED),
            keras.layers.RandomZoom(0.10, seed=SEED),
        ],
        name="augmentasi",
    )

    base = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False  # feature extraction

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = augmentation(inputs) if not fast else inputs
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(x)  # preprocessing menyatu di model
    x = base(x, training=False)
    pooled = keras.layers.GlobalAveragePooling2D()(x)
    dropped = keras.layers.Dropout(0.25)(pooled)
    outputs = keras.layers.Dense(len(IMAGE_CLASSES), activation="softmax", name="head")(dropped)

    model = keras.Model(inputs, outputs)
    t0 = time.time()

    if fast:
        # MODE CEPAT: base dibekukan, jadi outputnya tetap sama tiap epoch.
        # Hitung fitur 1280-dim SEKALI saja, lalu latih head-nya di atas fitur itu.
        # Hasil akhirnya tetap model end-to-end yang sama bentuknya.
        print("Mode cepat: menghitung fitur MobileNetV2 sekali...", flush=True)
        extractor = keras.Model(inputs, pooled)
        feat_train = extractor.predict(img_train, verbose=0)
        feat_val = extractor.predict(img_val, verbose=0)
        y_train = np.concatenate([y.numpy() for _, y in img_train])
        y_val = np.concatenate([y.numpy() for _, y in img_val])
        print(f"Fitur: train {feat_train.shape}, val {feat_val.shape}", flush=True)

        head = keras.Sequential(
            [
                keras.Input(shape=(feat_train.shape[1],)),
                keras.layers.Dropout(0.25),
                keras.layers.Dense(len(IMAGE_CLASSES), activation="softmax", name="head"),
            ]
        )
        head.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        head.fit(
            feat_train, y_train,
            validation_data=(feat_val, y_val),
            epochs=max(epochs, 30),
            batch_size=32,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True)],
            verbose=2,
        )
        model.get_layer("head").set_weights(head.get_layer("head").get_weights())
    else:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            img_train,
            validation_data=img_val,
            epochs=epochs,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=3, restore_best_weights=True
                )
            ],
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
        json.dumps({"img_size": list(IMG_SIZE), "test_accuracy": round(float(acc), 4)}),
        encoding="utf-8",
    )
    print("Tersimpan: image_model.keras, image_classes.json, image_meta.json", flush=True)


# ======================================================================
# TASK 2 - TEXT
# ======================================================================
def task_text(epochs, max_rows, batch_size, fast=False):
    banner("TASK 2 - ANALISIS SENTIMEN (DistilBERT multilingual)")
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
    )

    import os as _os

    torch.manual_seed(SEED)
    torch.set_num_threads(_os.cpu_count() or 4)  # pakai semua core
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | threads: {torch.get_num_threads()}", flush=True)
    MAX_LEN = 64 if fast else 128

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

    # buang teks yang labelnya bentrok, lalu dedupe
    consistent = df.groupby("key")["label"].transform("nunique").eq(1)
    df = df.loc[consistent].drop_duplicates("key").reset_index(drop=True)

    encoder = LabelEncoder()
    df["id"] = encoder.fit_transform(df["label"])
    print(f"Data terpakai: {len(df)} | kelas: {list(encoder.classes_)}", flush=True)

    if max_rows and max_rows < len(df):
        df, _ = train_test_split(
            df, train_size=max_rows, random_state=SEED, stratify=df["id"]
        )
        df = df.reset_index(drop=True)
        print(f"!! Subset dipakai: {len(df)} baris (--max-rows)", flush=True)

    train_i, val_i, test_i = split_data(df["id"].to_numpy())
    train, val, test = df.iloc[train_i], df.iloc[val_i], df.iloc[test_i]
    print(f"Train {len(train)} | Val {len(val)} | Test {len(test)}", flush=True)

    MODEL_NAME = "distilbert/distilbert-base-multilingual-cased"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)

    def loader(frame, shuffle=False):
        tokens = tokenizer(frame["teks"].tolist(), truncation=True, max_length=MAX_LEN)
        examples = []
        for i, label in enumerate(frame["id"]):
            example = {name: values[i] for name, values in tokens.items()}
            example["labels"] = int(label)
            examples.append(example)
        return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)

    train_dl, val_dl, test_dl = loader(train, True), loader(val), loader(test)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(encoder.classes_)
    ).to(device)
    if fast:
        # Bekukan embeddings + 3 layer transformer terbawah -> backward pass jauh lebih ringan.
        # Layer atas (yang paling menentukan untuk klasifikasi) tetap ikut dilatih.
        for param in model.distilbert.embeddings.parameters():
            param.requires_grad = False
        for layer in model.distilbert.transformer.layer[:3]:
            for param in layer.parameters():
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Mode cepat: max_len={MAX_LEN}, parameter dilatih {trainable/1e6:.1f}M dari {total/1e6:.1f}M", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-5
    )

    def run_epoch(dl, training=False, tag=""):
        model.train(training)
        loss_sum = correct = count = 0
        preds = []
        with torch.set_grad_enabled(training):
            for step, batch in enumerate(dl, 1):
                batch = {k: v.to(device) for k, v in batch.items()}
                if training:
                    optimizer.zero_grad(set_to_none=True)
                output = model(**batch)
                if training:
                    output.loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                labels = batch["labels"]
                predicted = output.logits.argmax(dim=1)
                count += len(labels)
                loss_sum += output.loss.item() * len(labels)
                correct += predicted.eq(labels).sum().item()
                preds.extend(predicted.cpu().tolist())
                if training and step % 50 == 0:
                    print(f"    {tag} step {step}/{len(dl)} loss={loss_sum / count:.4f}", flush=True)
        return loss_sum / count, correct / count, np.asarray(preds)

    best_val, no_improve, PATIENCE = float("inf"), 0, 2
    checkpoint = WORK / "text_best.pt"
    t0 = time.time()

    for epoch in range(epochs):
        tr_loss, tr_acc, _ = run_epoch(train_dl, True, f"ep{epoch + 1}")
        va_loss, va_acc, _ = run_epoch(val_dl)
        print(
            f"Epoch {epoch + 1}/{epochs} | loss={tr_loss:.4f} acc={tr_acc:.4f} "
            f"| val_loss={va_loss:.4f} val_acc={va_acc:.4f} "
            f"| {(time.time() - t0) / 60:.1f} menit",
            flush=True,
        )
        if va_loss < best_val:
            best_val, no_improve = va_loss, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping pada epoch {epoch + 1}", flush=True)
                break

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)

    _, _, predicted = run_epoch(test_dl)
    actual = test["id"].to_numpy()
    acc = accuracy_score(actual, predicted)
    print(f"\nAkurasi test: {acc:.4f}")
    print(classification_report(actual, predicted, target_names=encoder.classes_, zero_division=0))

    target = OUT_DIR / "text_model"
    model.cpu().save_pretrained(target)
    tokenizer.save_pretrained(target)
    (OUT_DIR / "text_classes.json").write_text(
        json.dumps(list(encoder.classes_)), encoding="utf-8"
    )
    print("Tersimpan: text_model/, text_classes.json", flush=True)


# ======================================================================
# TASK 3 - TABULAR
# ======================================================================
def task_tabular(pretrain_epochs, epochs):
    banner("TASK 3 - PREDIKSI INCOME (TabNet)")
    from pytorch_tabnet.pretraining import TabNetPretrainer
    from pytorch_tabnet.tab_model import TabNetClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    TARGET = "income_>50K"
    raw = pd.read_csv(TAB_PATH)
    df = raw.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)

    tab_x = df.drop(columns=[TARGET]).copy()
    encoder = LabelEncoder()
    tab_y = encoder.fit_transform(df[TARGET].astype(str))
    print(f"Data: {df.shape} | kelas: {list(encoder.classes_)}", flush=True)

    train_i, val_i, test_i = split_data(tab_y)

    num_cols = tab_x.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in tab_x.columns if c not in num_cols]
    tab_x[num_cols] = tab_x[num_cols].replace([np.inf, -np.inf], np.nan)
    for col in cat_cols:
        tab_x[col] = tab_x[col].map(lambda v: str(v) if pd.notna(v) else np.nan)

    preprocessing = ColumnTransformer(
        [
            ("numerik", make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
            ), num_cols),
            ("kategori", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="__MISSING__"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), cat_cols),
        ]
    )

    X_train = preprocessing.fit_transform(tab_x.iloc[train_i]).astype(np.float32)
    X_val = preprocessing.transform(tab_x.iloc[val_i]).astype(np.float32)
    X_test = preprocessing.transform(tab_x.iloc[test_i]).astype(np.float32)
    y_train, y_val, y_test = tab_y[train_i], tab_y[val_i], tab_y[test_i]
    print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}", flush=True)

    ARCH = {"n_d": 16, "n_a": 16, "n_steps": 3, "gamma": 1.3, "seed": SEED, "verbose": 1}
    batch = min(256, len(X_train))
    virtual_batch = min(64, batch)

    t0 = time.time()
    pretrainer = TabNetPretrainer(**ARCH)
    pretrainer.fit(
        X_train=X_train,
        eval_set=[X_val],
        pretraining_ratio=0.4,
        max_epochs=pretrain_epochs,
        patience=5,
        batch_size=batch,
        virtual_batch_size=virtual_batch,
        drop_last=True,
    )

    model = TabNetClassifier(**ARCH)
    model.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_name=["train", "val"],
        eval_metric=["accuracy", "logloss"],
        from_unsupervised=pretrainer,
        max_epochs=epochs,
        patience=7,
        batch_size=batch,
        virtual_batch_size=virtual_batch,
        drop_last=True,
    )
    print(f"Durasi training: {(time.time() - t0) / 60:.1f} menit", flush=True)

    predicted = model.predict(X_test).astype(int)
    acc = accuracy_score(y_test, predicted)
    print(f"\nAkurasi test: {acc:.4f}")
    print(classification_report(y_test, predicted, target_names=[str(c) for c in encoder.classes_], zero_division=0))

    joblib.dump(preprocessing, OUT_DIR / "tab_preprocessing.pkl")
    joblib.dump(encoder, OUT_DIR / "tab_encoder.pkl")
    model.save_model(str(OUT_DIR / "tabnet_model"))  # otomatis jadi .zip
    (OUT_DIR / "tab_columns.json").write_text(
        json.dumps(
            {
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "target": TARGET,
                "test_accuracy": round(float(acc), 4),
                "cat_options": {
                    col: sorted(tab_x[col].dropna().unique().tolist()) for col in cat_cols
                },
                "num_ranges": {
                    col: [float(tab_x[col].min()), float(tab_x[col].max())] for col in num_cols
                },
            }
        ),
        encoding="utf-8",
    )
    print("Tersimpan: tab_preprocessing.pkl, tab_encoder.pkl, tabnet_model.zip, tab_columns.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", choices=["1", "2", "3", "all"])
    ap.add_argument("--epochs", type=int, default=None, help="override jumlah epoch")
    ap.add_argument("--max-rows", type=int, default=None, help="Task 2: pakai subset data")
    ap.add_argument("--batch-size", type=int, default=16, help="Task 2")
    ap.add_argument("--fast", action="store_true", help="mode cepat (lihat README)")
    args = ap.parse_args()

    if args.task in ("1", "all"):
        task_image(args.epochs or 10, fast=args.fast)
    if args.task in ("3", "all"):
        task_tabular(20, args.epochs or 30)
    if args.task in ("2", "all"):
        task_text(args.epochs or 5, args.max_rows, args.batch_size, fast=args.fast)

    print("\nSelesai. Isi folder src/model/:")
    for p in sorted(OUT_DIR.iterdir()):
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size
        print(f"  {p.name:28s} {size / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()
