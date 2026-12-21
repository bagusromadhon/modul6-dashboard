"""
Dashboard Modul 6 - Web Model Deployment
Menggabungkan 3 model Modul 5 (Transfer Learning):
  Tab 1: Klasifikasi Gambar  -> MobileNetV2 (Keras)
  Tab 2: Analisis Sentimen   -> DistilBERT (PyTorch / HuggingFace)
  Tab 3: Prediksi Income     -> TabNet (pytorch-tabnet)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

MODEL_DIR = Path(__file__).parent / "model"
EXTRA_DIR = Path(__file__).parent.parent / "extra_model" / "model"

st.set_page_config(
    page_title="Dashboard Transfer Learning - Modul 5 & 6",
    page_icon="🧠",
    layout="wide",
)


# ======================================================================
# Helper: tampilkan pesan rapi kalau file model belum ada, tanpa crash
# ======================================================================
def missing_files_warning(missing, tab_name):
    st.warning(
        f"Model untuk **{tab_name}** belum ditemukan. "
        "Jalankan cell export di notebook Modul 5 (lihat `colab_export_artifacts.py`), "
        "lalu letakkan hasilnya di folder `src/model/`.\n\n"
        f"File yang belum ada: {', '.join(missing)}"
    )


# ======================================================================
# TAB 1 - IMAGE (MobileNetV2 / Keras)
# ======================================================================
@st.cache_resource(show_spinner="Memuat model gambar...")
def load_image_model():
    model_path = MODEL_DIR / "image_model.keras"
    classes_path = MODEL_DIR / "image_classes.json"
    meta_path = MODEL_DIR / "image_meta.json"

    missing = [p.name for p in (model_path, classes_path) if not p.exists()]
    if missing:
        return None, None, None, None, missing

    import tensorflow as tf  # import lazy: baru di-load kalau file model sudah ada

    model = tf.keras.models.load_model(model_path)
    classes = json.loads(classes_path.read_text())
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    img_size = tuple(meta.get("img_size", (160, 160)))
    return model, classes, img_size, meta, []


def render_image_tab():
    model, classes, img_size, meta, missing = load_image_model()
    if missing:
        st.header("🖼️ Klasifikasi Gambar (Rock / Paper / Scissors)")
        st.caption("Model: MobileNetV2 (transfer learning, feature extraction) - Modul 5 Task 1")
        missing_files_warning(missing, "Klasifikasi Gambar")
        return

    if meta.get("simulation"):
        st.header("🖼️ Klasifikasi Gambar (Rock / Paper / Scissors)")
        st.caption("Model: CNN kecil dari nol — **(Simulasi sementara, bukan MobileNetV2)**")
        st.warning(
            "⚠️ Ini **model simulasi**, bukan transfer learning sesuai Modul 5 Task 1. "
            + meta.get("simulation_note", "")
            + f" Akurasi test simulasi: **{meta.get('test_accuracy', 0) * 100:.1f}%**."
        )
    else:
        st.header("🖼️ Klasifikasi Gambar (Rock / Paper / Scissors)")
        st.caption("Model: MobileNetV2 (transfer learning, feature extraction) - Modul 5 Task 1")

    uploaded = st.file_uploader("Upload gambar tangan (batu/kertas/gunting)", type=["jpg", "jpeg", "png"])

    col_img, col_result = st.columns([1, 1])

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        with col_img:
            st.image(image, caption="Gambar yang diupload", use_container_width=True)

        resized = image.resize(img_size)
        batch = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)  # 0-255, Rescaling sudah di dalam model

        probs = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))

        with col_result:
            st.subheader(f"Prediksi: **{classes[pred_idx].upper()}**")
            st.metric("Tingkat keyakinan", f"{probs[pred_idx] * 100:.1f}%")
            st.bar_chart(pd.Series(probs, index=classes, name="Probabilitas"))
    else:
        st.info("Upload gambar untuk melihat prediksi.")


# ======================================================================
# TAB 2 - TEXT (DistilBERT / PyTorch)
# ======================================================================
@st.cache_resource(show_spinner="Memuat model teks...")
def load_text_model():
    """Dua jalur: pipeline sklearn (simulasi, text_pipeline.pkl) atau DistilBERT asli
    (text_model/). Pipeline sklearn diprioritaskan kalau dua-duanya ada."""
    sklearn_path = MODEL_DIR / "text_pipeline.pkl"
    classes_path = MODEL_DIR / "text_classes.json"
    meta_path = MODEL_DIR / "text_meta.json"
    hf_path = MODEL_DIR / "text_model"

    if sklearn_path.exists() and classes_path.exists():
        pipeline = joblib.load(sklearn_path)
        classes = json.loads(classes_path.read_text())
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return "sklearn", pipeline, classes, meta, []

    missing = []
    if not hf_path.exists():
        missing.append("text_model/ (atau text_pipeline.pkl)")
    if not classes_path.exists():
        missing.append("text_classes.json")
    if missing:
        return None, None, None, None, missing

    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # lazy import

    tokenizer = AutoTokenizer.from_pretrained(hf_path)
    model = AutoModelForSequenceClassification.from_pretrained(hf_path)
    model.eval()
    classes = json.loads(classes_path.read_text())
    return "hf", (model, tokenizer), classes, {}, []


def render_text_tab():
    kind, bundle, classes, meta, missing = load_text_model()
    if missing:
        st.header("📝 Analisis Sentimen Teks")
        st.caption("Model: DistilBERT multilingual (fine-tuned penuh) - Modul 5 Task 2")
        missing_files_warning(missing, "Analisis Sentimen")
        return

    if kind == "sklearn":
        st.header("📝 Analisis Sentimen Teks")
        st.caption("Model: TF-IDF + Logistic Regression — **(Simulasi sementara, bukan DistilBERT)**")
        st.warning(
            "⚠️ Ini **model simulasi**, bukan fine-tuning DistilBERT sesuai Modul 5 Task 2. "
            + meta.get("simulation_note", "")
            + f" Akurasi test simulasi: **{meta.get('test_accuracy', 0) * 100:.1f}%**."
        )
    else:
        st.header("📝 Analisis Sentimen Teks")
        st.caption("Model: DistilBERT multilingual (fine-tuned penuh) - Modul 5 Task 2")

    text_input = st.text_area("Masukkan teks/ulasan:", placeholder="Contoh: Pelayanannya sangat memuaskan...")

    if st.button("Analisis Sentimen", type="primary") and text_input.strip():
        if kind == "sklearn":
            pipeline = bundle
            probs = pipeline.predict_proba([text_input])[0]
        else:
            import torch

            model, tokenizer = bundle
            tokens = tokenizer(text_input, truncation=True, max_length=128, return_tensors="pt")
            with torch.no_grad():
                logits = model(**tokens).logits[0]
            probs = torch.softmax(logits, dim=0).numpy()

        pred_idx = int(np.argmax(probs))
        st.subheader(f"Prediksi: **{classes[pred_idx].upper()}**")
        st.metric("Tingkat keyakinan", f"{probs[pred_idx] * 100:.1f}%")
        st.bar_chart(pd.Series(probs, index=classes, name="Probabilitas"))
    elif not text_input.strip():
        st.info("Masukkan teks lalu klik tombol 'Analisis Sentimen'.")


# ======================================================================
# TAB 3 - TABULAR (TabNet)
# ======================================================================
@st.cache_resource(show_spinner="Memuat model tabular...")
def load_tabular_model():
    preproc_path = MODEL_DIR / "tab_preprocessing.pkl"
    encoder_path = MODEL_DIR / "tab_encoder.pkl"
    model_path = MODEL_DIR / "tabnet_model.zip"
    columns_path = MODEL_DIR / "tab_columns.json"

    missing = [p.name for p in (preproc_path, encoder_path, model_path, columns_path) if not p.exists()]
    if missing:
        return None, None, None, None, missing

    from pytorch_tabnet.tab_model import TabNetClassifier  # lazy import

    preprocessing = joblib.load(preproc_path)
    encoder = joblib.load(encoder_path)
    model = TabNetClassifier()
    model.load_model(str(model_path))
    columns = json.loads(columns_path.read_text())
    return model, preprocessing, encoder, columns, []


def render_tabular_tab():
    st.header("📊 Prediksi Income (>50K / <=50K)")
    st.caption("Model: TabNet (self-supervised pretraining + fine-tuning) - Modul 5 Task 3")

    model, preprocessing, encoder, columns, missing = load_tabular_model()
    if missing:
        missing_files_warning(missing, "Prediksi Income")
        return

    num_cols = columns["num_cols"]
    cat_cols = columns["cat_cols"]
    cat_options = columns["cat_options"]
    num_ranges = columns["num_ranges"]

    with st.form("tabular_form"):
        st.markdown("**Isi data berikut:**")
        row = {}
        col_a, col_b = st.columns(2)

        for i, col in enumerate(num_cols):
            lo, hi = num_ranges[col]
            target_col = col_a if i % 2 == 0 else col_b
            row[col] = target_col.number_input(
                col, min_value=float(lo), max_value=float(hi), value=float((lo + hi) / 2)
            )

        for i, col in enumerate(cat_cols):
            target_col = col_a if i % 2 == 0 else col_b
            row[col] = target_col.selectbox(col, options=cat_options[col])

        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        input_df = pd.DataFrame([row])[num_cols + cat_cols]
        X = preprocessing.transform(input_df).astype(np.float32)

        pred = model.predict(X).astype(int)[0]
        proba = model.predict_proba(X)[0]
        label = encoder.inverse_transform([pred])[0]

        st.subheader(f"Prediksi: **Income {'> 50K' if str(label) == '1' else '<= 50K'}**")
        st.metric("Tingkat keyakinan", f"{proba[pred] * 100:.1f}%")
        st.bar_chart(pd.Series(proba, index=[str(c) for c in encoder.classes_], name="Probabilitas"))

        with st.expander("Lihat 10 fitur paling berpengaruh (feature importance model)"):
            importance = pd.Series(
                model.feature_importances_,
                index=preprocessing.get_feature_names_out(),
            )
            st.bar_chart(importance.nlargest(10).sort_values())


# ======================================================================
# TAB 4 - EXTRA MODEL (Wine Recognition / RandomForest)
# ======================================================================
@st.cache_resource(show_spinner="Memuat extra model...")
def load_wine_model():
    pipe_path = EXTRA_DIR / "wine_pipeline.pkl"
    meta_path = EXTRA_DIR / "wine_meta.json"

    missing = [p.name for p in (pipe_path, meta_path) if not p.exists()]
    if missing:
        return None, None, missing

    pipeline = joblib.load(pipe_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return pipeline, meta, []


def render_extra_tab():
    st.header("🍷 Extra Model - Klasifikasi Kultivar Anggur")
    st.caption(
        "Model & dataset DI LUAR Modul 5: Wine Recognition (UCI) + "
        "Pipeline(StandardScaler -> RandomForest). Versi Flask-nya ada di `extra_model/app_flask.py`."
    )

    pipeline, meta, missing = load_wine_model()
    if missing:
        st.warning(
            "Artefak extra model belum ada. Jalankan: "
            "`python extra_model/train_extra_model.py`\n\n"
            f"File yang belum ada: {', '.join(missing)}"
        )
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi test", f"{meta['test_accuracy'] * 100:.2f}%")
    c2.metric("CV 5-fold", f"{meta['cv_accuracy_mean'] * 100:.2f}%", f"± {meta['cv_accuracy_std'] * 100:.2f}%")
    c3.metric("Sampel / Fitur", f"{meta['n_samples']} / {meta['n_features']}")

    st.divider()

    features = meta["feature_names"]
    examples = meta["examples"]

    preset = st.selectbox(
        "Isi otomatis dari contoh data asli (atau pilih 'Manual' untuk mengisi sendiri):",
        options=["Manual"] + list(examples.keys()),
    )
    base = examples.get(preset, {name: meta["feature_ranges"][name]["default"] for name in features})

    with st.form("wine_form"):
        row = {}
        cols = st.columns(3)
        for i, name in enumerate(features):
            r = meta["feature_ranges"][name]
            row[name] = cols[i % 3].number_input(
                name.replace("_", " "),
                min_value=float(r["min"]),
                max_value=float(r["max"]),
                value=float(base[name]),
                step=float(r["step"]),
                key=f"wine_{name}_{preset}",
            )
        submitted = st.form_submit_button("Prediksi Kultivar", type="primary")

    if submitted:
        input_df = pd.DataFrame([row])[features]  # urutan kolom harus sama dengan training
        probs = pipeline.predict_proba(input_df)[0]
        pred_idx = int(np.argmax(probs))

        st.subheader(f"Prediksi: **{meta['class_names'][pred_idx]}**")
        st.metric("Tingkat keyakinan", f"{probs[pred_idx] * 100:.1f}%")
        st.bar_chart(pd.Series(probs, index=meta["class_names"], name="Probabilitas"))

        with st.expander("Lihat 8 fitur paling berpengaruh"):
            imp = pd.Series(meta["feature_importances"])
            st.bar_chart(imp.nlargest(8).sort_values())


# ======================================================================
# MAIN
# ======================================================================
def main():
    st.title("🧠 Dashboard Transfer Learning")
    st.markdown(
        "Dashboard ini menggabungkan **3 model** yang dibangun dengan transfer learning di Modul 5: "
        "klasifikasi gambar, analisis sentimen teks, dan prediksi tabular. "
        "Pilih tab di bawah untuk mencoba masing-masing model."
    )

    with st.sidebar:
        st.header("Tentang Dashboard")
        st.write("Dibangun dengan **Streamlit** + **PDM**, Modul 6 - Web Model Deployment.")
        st.markdown("---")
        st.markdown("**Model yang digunakan:**")
        st.markdown("- 🖼️ MobileNetV2 (TensorFlow/Keras)")
        st.markdown("- 📝 DistilBERT (PyTorch/HuggingFace)")
        st.markdown("- 📊 TabNet (pytorch-tabnet)")
        st.markdown("- 🍷 RandomForest - **extra model** (scikit-learn)")
        st.markdown("---")
        st.info(
            "Tab 1-3 butuh artefak Modul 5 di `src/model/`. "
            "Tab Extra Model sudah berisi artefak dan langsung bisa dicoba."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🖼️ Klasifikasi Gambar", "📝 Analisis Sentimen", "📊 Prediksi Income", "🍷 Extra Model"]
    )

    with tab1:
        render_image_tab()
    with tab2:
        render_text_tab()
    with tab3:
        render_tabular_tab()
    with tab4:
        render_extra_tab()


if __name__ == "__main__":
    main()
