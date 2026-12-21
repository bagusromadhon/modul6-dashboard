# Dashboard Modul 6 - Web Model Deployment

Dashboard Streamlit yang menggabungkan **3 model transfer learning** dari Modul 5:

| Tab | Model | Framework |
|---|---|---|
| Klasifikasi Gambar | MobileNetV2 (batu/kertas/gunting) | TensorFlow/Keras |
| Analisis Sentimen | DistilBERT multilingual | PyTorch/HuggingFace |
| Prediksi Income | TabNet (self-supervised pretraining) | pytorch-tabnet |
| Extra Model | RandomForest - Wine Recognition (UCI) | scikit-learn |

## 1. Siapkan model dari Modul 5 (di Google Colab)

1. Buka notebook Modul 5 kamu (`Copy_of_MODULE_5_MACHINE_LEARNING_TRANSFER_LEARNING_1.ipynb`).
2. Jalankan semua cell seperti biasa sampai Task 1, 2, dan 3 selesai dilatih (jangan restart runtime di antaranya, karena cell export butuh variabel `img_model`, `text_model`, `tab_model`, dll yang masih ada di memori).
3. Copy isi file `colab_export_artifacts.py` (ada di folder ini) ke cell baru paling bawah, lalu jalankan.
4. Cell itu akan otomatis men-download `model_export.zip` ke komputer kamu.
5. Extract isi zip tersebut ke folder `src/model/` di project ini, sehingga strukturnya jadi:

```
modul6-dashboard/
├── src/
│   ├── app.py
│   └── model/
│       ├── image_model.keras
│       ├── image_classes.json
│       ├── image_meta.json
│       ├── text_model/
│       │   ├── config.json
│       │   ├── model.safetensors (atau pytorch_model.bin)
│       │   └── tokenizer files...
│       ├── text_classes.json
│       ├── tab_preprocessing.pkl
│       ├── tab_encoder.pkl
│       ├── tabnet_model.zip
│       └── tab_columns.json
├── pyproject.toml
├── requirements.txt
└── README.md
```

> **Catatan dependensi.** `requirements.txt` sengaja hanya berisi paket ringan
> (streamlit, pandas, numpy, scikit-learn, pillow, joblib, flask) supaya build di
> Streamlit Community Cloud berhasil. Paket berat untuk 3 model Modul 5
> (tensorflow-cpu, torch, transformers, pytorch-tabnet, total ~1.5 GB) dipisah ke
> `requirements-models.txt` dan di-install hanya saat menjalankan lokal:
> `pip install -r requirements-models.txt`. File `.python-version` memaksa Python 3.11,
> karena default Streamlit Cloud (3.14) belum punya wheel untuk sebagian paket ini.

## 1b. Alternatif: latih ulang model Modul 5 SECARA LOKAL (tanpa Colab)

Kalau tidak ingin lewat Colab, ketiga model bisa dilatih ulang di komputer sendiri
dengan `train_modul5_local.py`. Script ini mereplikasi notebook Modul 5 (arsitektur,
split 70/15/15 stratified, dan hyperparameter yang sama) lalu menyimpan artefaknya
langsung ke `src/model/`.

Syarat: `citra.zip`, `teks.csv`, dan `tabular.csv` ada di folder yang ditunjuk
variabel `DATA_DIR` di dalam script (default `C:\Users\bagus\Downloads`).

```bash
pip install -r requirements-models.txt   # tensorflow-cpu, torch, transformers, pytorch-tabnet

python train_modul5_local.py --task 3    # TabNet       (paling cepat)
python train_modul5_local.py --task 1    # MobileNetV2
python train_modul5_local.py --task 2    # DistilBERT   (paling lama di CPU)
```

**Catatan durasi di CPU.** Task 2 full (±12.000 baris x 5 epoch) bisa 2-4 jam.
Untuk versi cepat (~20-30 menit, akurasi sedikit lebih rendah dan menyimpang dari
setelan notebook):

```bash
python train_modul5_local.py --task 2 --max-rows 4000 --epochs 2
```

Artefak hasil training **tidak di-commit** (lihat `.gitignore`): DistilBERT saja
sekitar 500 MB, di atas limit file GitHub 100 MB. Jadi tab 1-3 hidup di lokal,
sementara versi yang ter-deploy hanya menampilkan tab Extra Model yang aktif.

## 2. Install dependencies

Pakai PDM (sesuai modul):

```bash
pdm install
pdm run start
```

Atau pakai pip biasa kalau PDM bermasalah:

```bash
pip install -r requirements.txt
streamlit run src/app.py
```

## 3. Jalankan

```bash
streamlit run src/app.py
```

Buka `http://localhost:8501` di browser. Kalau folder `src/model/` masih kosong, dashboard tetap bisa dibuka — tiap tab akan menampilkan pesan file mana yang belum ada, bukan error/crash.

## Deskripsi Model

### Task 1 - Klasifikasi Gambar
MobileNetV2 (ImageNet, dibekukan) + head custom (GlobalAveragePooling2D -> Dropout -> Dense softmax). Input gambar di-resize ke 160x160, preprocessing (Rescaling 1/127.5, offset -1) sudah menyatu di dalam model, jadi gambar bisa langsung dikirim dalam skala 0-255. Akurasi test: 98,68%.

### Task 2 - Analisis Sentimen
DistilBERT multilingual (`distilbert/distilbert-base-multilingual-cased`), fine-tuning penuh (bukan cuma head) lewat training loop PyTorch manual dengan early stopping berbasis val_loss. Akurasi test: 85,80%.

### Task 3 - Prediksi Income
TabNet dengan self-supervised pretraining (`TabNetPretrainer`) lalu fine-tuning (`TabNetClassifier` dengan `from_unsupervised`). Preprocessing pakai `ColumnTransformer` (StandardScaler untuk numerik, OneHotEncoder untuk kategorikal). Akurasi test: 85,37%.

## Hasil & Analisis

| Task | Model | Akurasi Test |
|---|---|---|
| 1 - Gambar | MobileNetV2 (Colab, belum dijalankan) | 98,68%* |
| 2 - Teks | DistilBERT (Colab, belum dijalankan) | 85,80%* |
| 3 - Tabular | TabNet (dilatih lokal) | 85-90%** |
| Extra - Wine (Flask) | RandomForest + Scaler | 96,65% (CV 5-fold) |

\* Angka target sesuai notebook Modul 5 (MobileNetV2/DistilBERT), dicapai lewat Colab dengan GPU.
\*\* TabNet dilatih ulang lokal (`train_modul5_local.py --task 3`), hasil aktual bisa dicek di log training.

### Catatan penting: model simulasi sementara di Task 1 & 2

Saat koneksi internet bermasalah (gagal download bobot pretrained ImageNet/HuggingFace
Hub), dashboard tetap dibuat **bisa berfungsi penuh** dengan model pengganti sementara
yang dilatih dari nol, tanpa internet, dari dataset Modul 5 yang sama:

| Task | Pengganti sementara | Akurasi test |
|---|---|---|
| 1 - Gambar | CNN kecil dari nol (`train_modul5_simulation.py`) | **92,3%** |
| 2 - Teks | TF-IDF + Logistic Regression | **77,9%** |

**Ini BUKAN transfer learning** sesuai tuntutan Modul 5 - dashboard menampilkan
peringatan jelas di tab terkait saat model simulasi yang aktif (lihat `simulation: true`
di `image_meta.json` / `text_meta.json`). Begitu MobileNetV2/DistilBERT asli tersedia
(lewat Colab GPU atau internet pulih), jalankan `train_modul5_local.py --task 1` /
`--task 2`, artefak simulasi otomatis tertimpa dan dashboard kembali memakai model asli
tanpa perlu ubah kode apa pun.

**Temuan menarik saat menguji model teks simulasi**: dataset `teks.csv` memiliki label
yang noisy - kalimat yang terdengar negatif ("stopped working... piece of junk") banyak
dilabel "neutral", bukan "negative". Kemungkinan label dibuat dari bucket skor bintang
(`review_score`), bukan murni analisis sentimen kalimat. Kelas juga tidak seimbang:
positive 9.503, neutral 6.303, negative cuma 1.534. Ini bukan bug model - perilaku
prediksinya konsisten dengan pola di data training.

---

## Extra Model (Flask) - Wine Cultivar Classifier

Bagian **Extra Model** dari lab assignment: satu model **di luar Modul 5**, disajikan
lewat **Flask** (bukan Streamlit), lengkap dengan UI buatan sendiri + REST API.

| | |
|---|---|
| Dataset | Wine Recognition (UCI) - `sklearn.datasets.load_wine`, 178 sampel, 13 fitur kimia, 3 kelas kultivar |
| Model | `Pipeline(StandardScaler -> RandomForestClassifier(n_estimators=300))` |
| Akurasi test | **100.00%** (test set 36 sampel) |
| Akurasi CV 5-fold | **96.65% ± 2.07%** (angka yang lebih jujur, karena test set-nya kecil) |

### Cara menjalankan

```bash
# 1. latih + simpan artefak (sekali saja)
python extra_model/train_extra_model.py

# 2. jalankan dashboard Flask
python extra_model/app_flask.py
# buka http://127.0.0.1:5000
```

Lewat PDM: `pdm run train-extra` lalu `pdm run flask`.

### Isi dashboard
- Form 13 fitur kimia, tiap input menampilkan rentang nilai asli dari dataset.
- Tombol **Contoh class_0 / class_1 / class_2** untuk mengisi form otomatis dari data asli.
- Kartu hasil: kelas prediksi, tingkat keyakinan, dan bar probabilitas tiap kelas.
- Panel **feature importance** 8 fitur paling berpengaruh.
- Validasi input: field kosong/bukan angka dibalas pesan error, bukan crash.

### REST API (kelebihan Flask dibanding Streamlit)

```bash
POST /api/predict   # JSON 13 fitur -> {"ok": true, "prediction": "class_0", "confidence": 100.0, "probabilities": {...}}
GET  /api/meta      # metadata model: akurasi, nama fitur, rentang, feature importance
```

Karena model diekspos sebagai API, aplikasi lain (mobile, frontend JS, server lain)
bisa ikut memakainya - sesuatu yang tidak disediakan dashboard Streamlit.

### Kenapa Flask untuk bagian ini
Streamlit membangun UI secara otomatis dari pemanggilan fungsi Python, jadi cepat untuk
prototipe tapi tampilannya terbatas pada komponen bawaan. Flask memberi kontrol penuh atas
HTML/CSS/JS dan rute, serta bisa melayani prediksi sebagai data murni lewat API. Konsep
deployment-nya sendiri sama: model dilatih sekali, disimpan ke file (`wine_pipeline.pkl`),
lalu di-load sekali saat server start - bukan dilatih ulang tiap request. Preprocessing
(`StandardScaler`) ikut tersimpan di dalam Pipeline, sehingga data baru diproses persis
seperti saat training, dan urutan kolom input dipaksa mengikuti urutan training.

### Struktur
```
extra_model/
├── train_extra_model.py     # training + simpan artefak
├── app_flask.py             # server Flask: halaman web + REST API
├── templates/
│   ├── index.html           # dashboard
│   └── error.html           # ditampilkan kalau artefak belum ada
└── model/
    ├── wine_pipeline.pkl    # scaler + RandomForest
    └── wine_meta.json       # metadata untuk membangun form & panel
```

---

## Live Demo

**Dashboard Streamlit (3 model Modul 5):**
https://modul6-dashboard-bagusromadhon.streamlit.app

Repo: https://github.com/bagusromadhon/modul6-dashboard

Extra model (Flask) berjalan lokal - Streamlit Community Cloud hanya melayani app
Streamlit, jadi dashboard Flask dijalankan dengan `python extra_model/app_flask.py`.
