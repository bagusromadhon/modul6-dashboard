"""
EXTRA MODEL (Lab Assignment Modul 6 - bagian "Extra Model").

Model & dataset DI LUAR Modul 5:
  - Dataset : Wine Recognition (UCI, via sklearn.datasets.load_wine)
               178 sampel, 13 fitur kimia, 3 kelas kultivar anggur.
  - Model   : Pipeline(StandardScaler -> RandomForestClassifier)
               (ensemble tree, beda keluarga algoritma dari CNN/BERT/TabNet di Modul 5)

Hasil training disimpan ke extra_model/model/ supaya dashboard Flask
tinggal load artefak tanpa melatih ulang (konsep "Saving a Model" di Modul 6).
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    feature_names = list(X.columns)
    class_names = list(data.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Preprocessing + model jadi satu Pipeline, supaya scaler ikut tersimpan
    # dan data baru di Flask diproses persis seperti saat training.
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    cv = cross_val_score(pipe, X, y, cv=5)

    print(f"Akurasi test : {test_acc:.4f}")
    print(f"CV 5-fold    : {cv.mean():.4f} (+/- {cv.std():.4f})")
    print()
    print(classification_report(y_test, y_pred, target_names=class_names))

    importances = pipe.named_steps["clf"].feature_importances_

    # --- Simpan artefak (model + metadata untuk membangun form di Flask) ---
    joblib.dump(pipe, MODEL_DIR / "wine_pipeline.pkl")

    meta = {
        "dataset": "Wine Recognition (UCI) - sklearn.datasets.load_wine",
        "model": "Pipeline(StandardScaler -> RandomForestClassifier, n_estimators=300)",
        "n_samples": int(len(X)),
        "n_features": len(feature_names),
        "test_accuracy": round(test_acc, 4),
        "cv_accuracy_mean": round(float(cv.mean()), 4),
        "cv_accuracy_std": round(float(cv.std()), 4),
        "class_names": class_names,
        "feature_names": feature_names,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_importances": {
            name: round(float(val), 5) for name, val in zip(feature_names, importances)
        },
        # Rentang + nilai default (median) untuk slider/angka di form Flask
        "feature_ranges": {
            name: {
                "min": round(float(X[name].min()), 4),
                "max": round(float(X[name].max()), 4),
                "default": round(float(X[name].median()), 4),
                "step": round(float(max((X[name].max() - X[name].min()) / 200, 0.0001)), 4),
            }
            for name in feature_names
        },
        # Satu contoh per kelas, untuk tombol "Isi contoh" di dashboard
        "examples": {
            class_names[c]: {
                name: round(float(val), 4)
                for name, val in X[np.asarray(y) == c].iloc[0].items()
            }
            for c in range(len(class_names))
        },
    }
    (MODEL_DIR / "wine_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nArtefak tersimpan di: {MODEL_DIR}")
    print(" - wine_pipeline.pkl")
    print(" - wine_meta.json")


if __name__ == "__main__":
    main()
