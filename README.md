# Marindal AI Service

Layanan chatbot AI untuk aplikasi **Pawlet (Marindal Petshop)**. Dibangun dengan **FastAPI**, **Google Gemini**, dan **model Machine Learning (`.joblib`)** untuk normalisasi nama produk tahan typo/singkatan serta klasifikasi kategori produk. Chatbot menjawab pertanyaan bisnis (penjualan, modal, keuntungan, performa produk) dengan angka yang diambil langsung dari database MySQL lewat *tool*, bukan hasil tebakan model.

## Cara kerja

```
Frontend  ->  Backend (Express)  ->  AI Service (repo ini)  ->  Gemini (Function Calling)
                                            |
                                            +-> ML Service (.joblib: ProductNameNormalizer & Category Classifier)
                                            +-> MySQL (query SELECT terparameter + auto-sync katalog products)
```

- Frontend **tidak** memanggil AI service langsung. Semua permintaan lewat endpoint `POST /api/v1/ai/chat` di backend, yang meneruskannya ke `AI_SERVICE_URL`.
- Gemini memilih *tool* yang sesuai lewat function calling. **Model tidak pernah menulis SQL**. Query tetap ada di kode ini, dan tanggal dikirim sebagai parameter.
- Pada `get_product_summary`, nama barang yang diketik pengguna (termasuk singkatan/typo seperti `cc adul`, `whistas tuna`, `pasir 10l`) dinormalisasi terlebih dahulu oleh `ProductNameNormalizer` (yang di-sync otomatis dengan tabel `products` MySQL) sebelum query SQL dijalankan. Jika input ambigu (mis. `"whiskas"` saat ada beberapa varian), chatbot mengembalikan kandidat Top-3 dan meminta pengguna memperjelas.
- Hanya transaksi berstatus `active` yang dihitung. Transaksi `voided` diabaikan.
- Istilah "profit" berarti **keuntungan kotor** (penjualan dikurangi modal), bukan laba bersih.

## Struktur

```
app/
  main.py          # FastAPI, lifespan loader, system prompt, tool BI + ML, endpoint /chat & /health
  config.py        # Konfigurasi environment (Gemini, MySQL, path model, threshold ML, TTL sync)
  ml_service.py    # Loader .joblib, auto-sync katalog MySQL, disambiguasi Top-3, prediksi kategori
ml/
  __init__.py
  product_normalizer.py
  models/
    category_classifier_pawlet.joblib
    product_normalizer_pawlet.joblib
tests/
  test_ml_integration.py   # Uji unit & integrasi ML + RBAC (tanpa kuota Gemini)
requirements.txt
.env.example
```

## Prasyarat

- Python 3.10 atau lebih baru
- MySQL dengan database Pawlet (tabel `products`, `transactions`, dan `transaction_items` sudah terisi)
- API key Gemini dari [Google AI Studio](https://aistudio.google.com/apikey)

## Menjalankan di lokal

```bash
git clone https://github.com/Pawlet-Marindal/ai-service.git
cd ai-service

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # lalu isi GEMINI_API_KEY asli & kredensial DB
uvicorn app.main:app --reload
```

Service berjalan di `http://localhost:8000`. Dokumentasi interaktif ada di `http://localhost:8000/docs`, dan status model ML + sinkronisasi katalog dapat dicek di `GET http://localhost:8000/health`.

> Setiap membuka terminal baru, aktifkan lagi venv (`source venv/bin/activate`) sebelum menjalankan `uvicorn`.

## Variabel environment

| Variabel | Keterangan | Contoh |
|---|---|---|
| `GEMINI_API_KEY` | API key Gemini asli (wajib) | `AIza...` |
| `GEMINI_MODEL` | Nama model Gemini aktif | `gemini-2.5-flash` |
| `DB_HOST` | Host MySQL | `127.0.0.1` |
| `DB_PORT` | Port MySQL | `3306` |
| `DB_USER` | User MySQL | `root` |
| `DB_PASSWORD` | Password MySQL (boleh kosong untuk lokal tanpa password) | |
| `DB_NAME` | Nama database | `pawlet_db` |
| `NORMALIZER_HIGH_CONFIDENCE` | Batas skor minimal untuk langsung query SQL (opsional) | `0.55` |
| `NORMALIZER_MIN_CONFIDENCE` | Batas skor minimal kandidat relevan (opsional) | `0.35` |
| `NORMALIZER_AMBIGUITY_MARGIN` | Selisih minimal Top-1 vs Top-2 agar tidak dianggap ambigu (opsional) | `0.05` |
| `CATALOG_SYNC_TTL_SECONDS` | Interval auto-refresh katalog `products` MySQL dalam detik (opsional) | `300` |

File `.env` berisi rahasia dan sudah masuk `.gitignore`. **Jangan pernah di-commit.** Gunakan `.env.example` sebagai acuan.

## Endpoint

### `GET /health`

Memeriksa kesiapan service, status pemuatan model `.joblib`, sumber katalog aktif (`mysql` atau `joblib_fallback`), dan jumlah produk terindeks.

### `POST /chat`

Request:

```json
{
  "message": "Berapa penjualan whistas tuna bulan November 2026?",
  "role": "Pemilik"
}
```

| Field | Keterangan |
|---|---|
| `message` | Pertanyaan pengguna (wajib) |
| `role` | `Pemilik` atau `Karyawan`. Default `Karyawan` (hak paling terbatas). Diisi oleh backend dari JWT, bukan dari input pengguna. |

Response:

```json
{ "reply": "Untuk produk Whiskas Tuna Salmon pada 1–30 November 2026, terjual ... unit dengan total penjualan Rp ...." }
```

## Tool yang tersedia

| Tool | Fungsi | Akses |
|---|---|---|
| `get_sales_summary(start_date, end_date)` | Jumlah transaksi, item terjual, total penjualan | Semua role |
| `get_profit_summary(start_date, end_date)` | Total modal dan keuntungan kotor | **Pemilik saja** |
| `get_product_summary(product_name, start_date, end_date)` | Penjualan per produk dengan normalisasi ML tahan typo/singkatan + disambiguasi Top-3. Modal dan profit hanya tampil untuk Pemilik | Semua role (sebagian) |
| `predict_product_category(product_name)` | Prediksi kategori produk dari nama/singkatan menggunakan model ML `LinearSVC (.joblib)` + cek kecocokan katalog aktif | Semua role |

Format tanggal `YYYY-MM-DD`, maksimal rentang 366 hari. Pertanyaan umum di luar data toko dijawab dengan pengetahuan umum Gemini. Untuk angka toko, model diwajibkan memakai tool.

## Menyambungkan ke backend & Deploy Online

### Lokal

Di `.env` backend (repo `Pawlet-Marindal/backend`):

```env
AI_SERVICE_URL=http://localhost:8000/chat
```

### Deploy Online (Production / Staging)

Service FastAPI ini sudah *self-contained* (modul `ml/product_normalizer.py` dan kedua artefak `.joblib` berada di dalam repositori `ai-service/ml/`). Untuk menyajikan REST API secara online (mis. Railway, Render, atau Cloud Run):

1. Set *build command*:
   ```bash
   pip install -r requirements.txt
   ```
2. Set *start command*:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
   ```
3. Isi variabel environment (`GEMINI_API_KEY`, `GEMINI_MODEL`, `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`) pada platform hosting.
4. Verifikasi layanan aktif lewat `GET https://<domain-ai-service>/health` (`models_loaded: true`).
5. Arahkan backend Express ke URL publik tersebut pada environment backend:
   ```env
   AI_SERVICE_URL=https://<domain-ai-service>/chat
   ```

Backend harus mengirim `role` pengguna di body request ke service ini. Kalau `AI_SERVICE_URL` kosong, backend memakai jawaban lokal berbasis kata kunci.

Di frontend pastikan mode mock mati (`VITE_USE_MOCK=false` di `.env` frontend), karena dalam mode mock chat tidak pernah sampai ke backend.

## Evaluasi Model

Seluruh eksperimen pelatihan, validasi, visualisasi, dan ekspor model terdokumentasi di notebook `ml/Pawlet_ML_Pipeline.ipynb` menggunakan dataset primer UMKM `pawlet_all_sheets_merged.csv` (182 baris gabungan 4 sheet buku pembukuan Marindal Petshop, terdiri atas **176 variasi tulisan berlabel** untuk **79 produk unik** dan **10 kategori**, serta 6 baris `Rekap_Halaman`).

### 1. Pemeriksaan & Penanganan Keseimbangan Kelas

Pemeriksaan distribusi 10 kelas kategori pada 176 baris variasi berlabel menunjukkan **ketidakseimbangan kelas** (*class imbalance*) dengan rasio kelas mayoritas terhadap minoritas sebesar **16,5 : 1**:

| Kategori Produk | Jumlah Sampel Variasi | Proporsi |
|---|---:|---:|
| Makanan Kering Kucing | 66 | 37,50% |
| Lainnya | 18 | 10,23% |
| Aksesori | 17 | 9,66% |
| Pasir Kucing | 15 | 8,52% |
| Snack/Creamy Treat | 14 | 7,95% |
| Makanan Basah Kucing (Kaleng) | 13 | 7,39% |
| Makanan Basah Kucing (Pouch) | 12 | 6,82% |
| Vitamin dan Obat | 10 | 5,68% |
| Makanan Anjing | 7 | 3,98% |
| Perawatan | 4 | 2,27% |

**Penanganan yang diterapkan:**
1. **`class_weight="balanced"`** pada `LinearSVC`, `LogisticRegression`, dan `RandomForestClassifier` untuk memberi bobot penalti lebih besar secara proporsional pada kelas minoritas (`Perawatan`, `Makanan Anjing`, `Vitamin dan Obat`).
2. **Stratified Sampling** (`train_test_split(..., stratify=y)` dan `StratifiedKFold(n_splits=3)`) agar seluruh 10 kelas tetap terwakili proporsional pada data latih, validasi, dan uji.
3. **Metrik `Macro F1-score`** dipakai sebagai acuan utama pemilihan model (bukan sekadar *accuracy*) karena memberi bobot setara bagi kelas minoritas dan mayoritas.

### 2. Pembagian Data Uji Tersisih (*Hold-Out Evaluation*)

- **Task 1 — Klasifikasi Kategori Produk (10 kelas, `category_classifier_pawlet.joblib`):**
  - **Hold-Out Utama (80/20 Stratified):** 140 data latih dan **36 data uji tersisih** (`random_state=42`, `stratify=y`), dengan TF-IDF dipasang di dalam `scikit-learn Pipeline` agar bebas kebocoran data (*zero data leakage*).
  - **Validasi Tambahan 1 (*Zero-Leakage Photo Split*):** Dilatih hanya pada 79 `nama standar`, lalu diuji pada **97 variasi tulisan tangan asli dari foto buku** (`awal (dari foto)`).
  - **Validasi Tambahan 2 (*Unseen Product Group CV*):** 3-Fold `StratifiedGroupKFold` dikelompokkan per `id_produk` untuk mengukur generalisasi pada nama produk yang belum pernah dilihat saat pelatihan.
- **Task 2 — Normalisasi Nama Produk Baku (79 produk, `product_normalizer_pawlet.joblib`):**
  - **Hold-Out Murni (*Zero-Leakage*):** Referensi/index hanya memuat **79 `nama standar`**, sedangkan data uji tersisih adalah **97 variasi tulisan tangan/singkatan/typo asli dari foto buku** (`awal (dari foto)`). Metrik yang dipakai sesuai tugas *retrieval/matching*: **Top-1 Accuracy (Precision@1)**, **Top-3 Accuracy (Recall@3)**, dan **MRR (*Mean Reciprocal Rank*)**.

### 3. Perbandingan Model & Alasan Pemilihan Model Terbaik

#### Task 1 — Klasifikasi Kategori Produk (5 Model/Konfigurasi)

| Model | Test Accuracy (n=36) | Test Macro F1 | Test Weighted F1 | 3-Fold CV Macro F1 | Zero-Leak Photo Acc (79→97) | Unseen-Product GroupCV F1 |
|---|---:|---:|---:|---:|---:|---:|
| **LinearSVC (Tuned)** *(terpilih)* | **0,9722** | **0,9632** | **0,9681** | **0,7830** | **0,9588** | **0,5783** |
| LinearSVC (Default) | 0,9722 | 0,9632 | 0,9681 | 0,7807 | 0,9588 | 0,5481 |
| LogisticRegression | 0,9444 | 0,9457 | 0,9397 | 0,7760 | 0,9588 | 0,5795 |
| RandomForest | 0,8889 | 0,7267 | 0,8630 | 0,7352 | 0,9072 | 0,5600 |
| MultinomialNB (Baseline) | 0,8611 | 0,7182 | 0,8300 | 0,5209 | 0,8144 | 0,4541 |

- **Alasan pemilihan `LinearSVC (Tuned)`:** Mencapai skor tertinggi pada data uji tersisih (**Accuracy 0,9722**, **Macro F1 0,9632**, **Macro Precision 0,99**, **Macro Recall 0,95**, hanya **1 salah prediksi dari 36 sampel uji** yaitu `"flu cat"` yang terprediksi `Makanan Kering Kucing` alih-alih `Vitamin dan Obat`), unggul pada `3-Fold CV Macro F1` (**0,7830**), konsisten pada uji *zero-leakage* foto buku (**0,9588**), dan ukuran artefak sangat ringan (`134 KB`) dengan waktu inferensi milidetik.

#### Task 2 — Normalisasi Nama Produk Tahan Typo (6 Model/Konfigurasi, Uji 97 Tulisan Foto)

| Model / Konfigurasi | Top-1 Benar | Top-1 Accuracy (P@1) | Top-3 Accuracy (R@3) | MRR |
|---|---:|---:|---:|---:|
| Baseline SQL `LIKE '%query%'` | 11/97 | 0,1134 | 0,1134 | 0,1134 |
| TF-IDF Word (1,2) | 48/97 | 0,4948 | 0,6392 | 0,6063 |
| Fuzzy SequenceMatcher (Raw) | 80/97 | 0,8247 | 0,9897 | 0,9035 |
| TF-IDF Char_wb (2,4) (Raw) | 82/97 | 0,8454 | 0,9381 | 0,9001 |
| Hybrid Ensemble (Raw: `ng=(2,4), w=0.5`) | 85/97 | 0,8763 | 0,9897 | 0,9257 |
| **Hybrid Ensemble + Domain Prep (Tuned: `ng=(2,3), w=0.4`)** *(terpilih)* | **94/97** | **0,9691** | **1,0000** | **0,9828** |

- **Alasan pemilihan `Hybrid Ensemble + Domain Prep (Tuned)`:** Menggabungkan *TF-IDF Character N-gram* dan *Fuzzy SequenceMatcher* menutupi kelemahan pencarian SQL `LIKE` yang hanya berhasil **11,34%** pada tulisan tangan/singkatan. Pada 97 data uji tersisih, model terpilih meraih **Top-1 Accuracy 96,91% (94/97)**, **Top-3 Accuracy 100% (97/97)**, dan **MRR 0,9828**. Tiga kasus yang meleset di Top-1 (`"pasir iol"`, `"rc kitten"`, `"growzy"`) seluruhnya tetap muncul di **Top-3**, sehingga mekanisme disambiguasi Top-3 di `ai-service` mencegah salah tebak saat produksi.

### 4. Teknik Peningkatan Kinerja & Pengaruhnya

| Tugas | Teknik Peningkatan Kinerja | Sebelum Tuning | Sesudah Tuning | Pengaruh |
|---|---|---|---|---|
| **Task 1 (Kategori)** | `GridSearchCV` (`StratifiedKFold(3)`) pada `C ∈ [0.25..5.0]`, `char_wb ∈ [(2,4),(2,5),(3,5)]`, `word ∈ [(1,1),(1,2)]` → terbaik `C=2.0, char=(3,5), word=(1,1)` | CV3 Macro F1: `0,7807`<br>GroupCV F1: `0,5481` | CV3 Macro F1: **`0,7830`**<br>GroupCV F1: **`0,5783`** | CV3 Macro F1 naik **+0,0023** dan generalisasi pada produk baru (`GroupCV F1`) naik **+0,0302**, sambil mempertahankan Test Macro F1 `0,9632`. |
| **Task 2 (Normalizer)** | Grid tuning `char_ngram_range ∈ [(2,3)..(3,5)]`, `tfidf_weight ∈ [0.3..0.7]` + pra-pemrosesan ekspansi 5 singkatan domain petshop (`cc`, `rc`, `jr`, `gr`, `kg`) tanpa *hardcode* typo → terbaik `ng=(2,3), w=0.4` | Top-1: `0,8763` (85/97)<br>Top-3: `0,9897` (96/97)<br>MRR: `0,9257` | Top-1: **`0,9691`** (94/97)<br>Top-3: **`1,0000`** (97/97)<br>MRR: **`0,9828`** | Top-1 naik **+9,28 poin persen** (+85,57 poin persen vs baseline SQL `LIKE`), Top-3 mencapai **100%**, dan MRR naik **+0,0571**. |

### 5. Keterbatasan Model & Data

- Dataset primer UMKM berukuran 176 variasi (79 produk, 10 kategori) dengan kelas minoritas kecil (`Perawatan` 4 sampel), sehingga skor generalisasi produk benar-benar baru (`Unseen-Product GroupCV F1 = 0,5783`) lebih rendah dibanding split stratified; prediksi kategori digunakan sebagai **saran/rekomendasi** bagi pengguna.
- Pada produksi `ai-service`, `ProductNameNormalizer` di-`fit` ulang otomatis terhadap katalog tabel `products` MySQL aktif sehingga nama yang dicocokkan selalu sinkron dengan database toko.

## Cara menguji

### 1. Uji Unit & Integrasi ML + RBAC (tanpa kuota Gemini)

```bash
./venv/bin/python -m unittest tests/test_ml_integration.py -v
```

### 2. Uji End-to-End lewat Swagger / API

1. Pastikan `GEMINI_API_KEY` asli sudah terisi di `.env`, lalu jalankan `uvicorn app.main:app --reload`.
2. Buka `http://localhost:8000/health` dan pastikan `models_loaded: true`.
3. Buka `http://localhost:8000/docs`, pilih **POST /chat**, klik **Try it out**:
   - Uji `role: "Pemilik"` dengan pertanyaan penjualan produk typo (mis. `"penjualan whistas tuna bulan ini"`).
   - Uji `role: "Pemilik"` dengan nama ambigu (mis. `"penjualan whiskas bulan ini"`) → chatbot menampilkan pilihan varian.
   - Uji `role: "Karyawan"` menanyakan keuntungan → harus ditolak.
   - Uji `role: "Karyawan"` menanyakan kategori (`"cc adul masuk kategori apa?"`) → dijawab dari model `LinearSVC`.

## Catatan keamanan

- Model tidak menjalankan SQL bebas. Semua query ada di kode dan terparameter.
- Hak akses dicek di tool, dan `role` datang dari backend. Service ini sebaiknya tidak diekspos langsung ke internet.
- Jangan commit `.env` atau API key. Kalau key sempat ter-commit, buat key baru dan hapus yang lama.
