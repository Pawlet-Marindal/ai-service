# Marindal AI Service

Layanan chatbot AI untuk aplikasi **Pawlet (Marindal Petshop)**. Dibangun dengan **FastAPI** dan **Google Gemini**. Chatbot menjawab pertanyaan bisnis (penjualan, modal, keuntungan, performa produk) dengan angka yang diambil langsung dari database MySQL lewat *tool*, bukan hasil tebakan model.

## Cara kerja

```
Frontend  ->  Backend (Express)  ->  AI Service (repo ini)  ->  Gemini
                                            |
                                            +-> MySQL (query SELECT terparameter)
```

- Frontend **tidak** memanggil AI service langsung. Semua permintaan lewat endpoint `POST /api/v1/ai/chat` di backend, yang meneruskannya ke `AI_SERVICE_URL`.
- Gemini memilih *tool* yang sesuai lewat function calling. **Model tidak pernah menulis SQL**. Query tetap ada di kode ini, dan tanggal dikirim sebagai parameter.
- Hanya transaksi berstatus `active` yang dihitung. Transaksi `voided` diabaikan.
- Istilah "profit" berarti **keuntungan kotor** (penjualan dikurangi modal), bukan laba bersih.

## Struktur

```
app/
  main.py        # FastAPI, system prompt, tool BI, endpoint /chat
  config.py      # (belum dipakai)
requirements.txt
.env.example
```

## Prasyarat

- Python 3.10 atau lebih baru
- MySQL dengan database Pawlet (tabel `transactions` dan `transaction_items` sudah terisi)
- API key Gemini dari [Google AI Studio](https://aistudio.google.com/apikey)

## Menjalankan di lokal

```bash
git clone https://github.com/Pawlet-Marindal/ai-service.git
cd ai-service

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # lalu isi nilainya (lihat tabel di bawah)
uvicorn app.main:app --reload
```

Service berjalan di `http://localhost:8000`. Dokumentasi interaktif ada di `http://localhost:8000/docs`.

> Setiap membuka terminal baru, aktifkan lagi venv (`source venv/bin/activate`) sebelum menjalankan `uvicorn`.

## Variabel environment

| Variabel | Keterangan | Contoh |
|---|---|---|
| `GEMINI_API_KEY` | API key Gemini (wajib) | `AIza...` |
| `GEMINI_MODEL` | Nama model Gemini | `gemini-3.5-flash-lite` |
| `DB_HOST` | Host MySQL | `127.0.0.1` |
| `DB_PORT` | Port MySQL | `3306` |
| `DB_USER` | User MySQL | `root` |
| `DB_PASSWORD` | Password MySQL (boleh kosong untuk lokal tanpa password) | |
| `DB_NAME` | Nama database | `pawlet_db` |

File `.env` berisi rahasia dan sudah masuk `.gitignore`. **Jangan pernah di-commit.** Gunakan `.env.example` sebagai acuan.

## Endpoint

### `POST /chat`

Request:

```json
{
  "message": "Berapa penjualan bulan November 2026?",
  "role": "Pemilik"
}
```

| Field | Keterangan |
|---|---|
| `message` | Pertanyaan pengguna (wajib) |
| `role` | `Pemilik` atau `Karyawan`. Default `Karyawan` (hak paling terbatas). Diisi oleh backend dari JWT, bukan dari input pengguna. |

Response:

```json
{ "reply": "Total penjualan 1-30 November 2026 adalah Rp ... dari ... transaksi." }
```

## Tool yang tersedia

| Tool | Fungsi | Akses |
|---|---|---|
| `get_sales_summary(start_date, end_date)` | Jumlah transaksi, item terjual, total penjualan | Semua role |
| `get_profit_summary(start_date, end_date)` | Total modal dan keuntungan kotor | **Pemilik saja** |
| `get_product_summary(product_name, start_date, end_date)` | Penjualan per produk (cari lewat nama). Modal dan profit hanya tampil untuk Pemilik | Semua role (sebagian) |

Format tanggal `YYYY-MM-DD`, maksimal rentang 366 hari. Pertanyaan umum di luar data toko dijawab dengan pengetahuan umum Gemini. Untuk angka toko, model diwajibkan memakai tool.

## Menyambungkan ke backend

Di `.env` backend (repo `Pawlet-Marindal/backend`):

```
AI_SERVICE_URL=http://localhost:8000/chat
```

Backend harus mengirim `role` pengguna di body request ke service ini. Kalau `AI_SERVICE_URL` kosong, backend memakai jawaban lokal berbasis kata kunci.

Di frontend pastikan mode mock mati (`VITE_USE_MOCK=false` di `.env` frontend), karena dalam mode mock chat tidak pernah sampai ke backend.

## Cara menguji

1. Jalankan service, buka `http://localhost:8000/docs`, pilih **POST /chat**, klik **Try it out**.
2. Uji dengan `role: "Pemilik"` dan tanyakan penjualan serta keuntungan satu bulan. Bandingkan dengan query acuan di MySQL:

   ```sql
   SELECT COUNT(*) AS transaksi, SUM(total_sales) AS penjualan,
          SUM(total_cost) AS modal, SUM(total_profit) AS profit
   FROM transactions
   WHERE status = 'active'
     AND created_at >= '2026-11-01' AND created_at < '2026-12-01';
   ```

3. Uji dengan `role: "Karyawan"` dan tanyakan keuntungan. Harus ditolak.

## Catatan keamanan

- Model tidak menjalankan SQL bebas. Semua query ada di kode dan terparameter.
- Hak akses dicek di tool, dan `role` datang dari backend. Service ini sebaiknya tidak diekspos langsung ke internet.
- Jangan commit `.env` atau API key. Kalau key sempat ter-commit, buat key baru dan hapus yang lama.

## Belum ada / rencana

- Tool lain: produk terlaris, tren penjualan, perbandingan periode, stok rendah
- Informasi toko (alamat, jam operasional) dari tabel `settings`
- RAG untuk dokumen SOP dan FAQ toko
- Evaluasi akurasi otomatis dan uji keamanan (prompt injection, rate limit)
