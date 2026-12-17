"""Marindal AI Service — Chatbot BI FastAPI + Gemini + ML Product Normalizer & Category Classifier."""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Any

import pymysql
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel

from app import config
from app.ml_service import ml_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_genai_client: genai.Client | None = None


def get_genai_client() -> genai.Client:
    """Inisialisasi lazy Gemini Client dengan validasi API key yang jelas."""
    global _genai_client
    api_key = config.GEMINI_API_KEY
    if not api_key or api_key == "isi_api_key_kamu":
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY belum dikonfigurasi dengan API key asli di ai-service/.env.",
        )
    if _genai_client is None:
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client


def build_system_prompt() -> str:
    return f"""Kamu asisten Pawlet untuk Marindal Petshop. Hari ini {date.today()}.
Aturan:
- Angka bisnis toko (penjualan, modal, profit, produk) HARUS dari tool. Jangan mengarang.
- Jika tool menolak atau datanya tidak ada, sampaikan apa adanya.
- Profit = keuntungan kotor, bukan laba bersih.
- Jika tool get_product_summary mencocokkan nama produk yang dikoreksi dari singkatan/typo pengguna (field matched_product), sebutkan nama produk baku yang dipahami pada jawabanmu.
- Jika tool get_product_summary mengembalikan status 'ambiguous', JANGAN menebak angka. Tampilkan daftar kandidat produk dari field candidates dan minta pengguna memperjelas produk yang dimaksud.
- Jika tool get_product_summary mengembalikan status 'not_found', sampaikan bahwa produk tidak ditemukan di katalog aktif dan sebutkan saran terdekat (field suggestions) jika ada.
- Gunakan tool predict_product_category saat pengguna menanyakan kategori suatu nama/singkatan produk atau meminta saran kategori untuk produk baru.
- Pertanyaan umum di luar data toko boleh dijawab dengan pengetahuan umum. Jika tidak yakin atau infonya bisa sudah berubah, katakan begitu.
- Jawab singkat, jelas, dan ramah dalam bahasa Indonesia."""


def build_db_ssl() -> dict | None:
    """Bangun dict ssl untuk pymysql.connect saat DB_SSL diaktifkan.
    DB_SSL_CA boleh berupa path file atau string PEM langsung.
    """
    if not config.DB_SSL:
        return None
    ssl: dict = {}
    if config.DB_SSL_CA:
        ca = config.DB_SSL_CA.strip()
        if ca.startswith("-----BEGIN"):
            # String PEM langsung: pymysql butuh path file, simpan ke temp
            fd, path = tempfile.mkstemp(suffix=".pem")
            with os.fdopen(fd, "w") as f:
                f.write(ca)
            ssl["ca"] = path
        else:
            ssl["ca"] = ca
    if not config.DB_SSL_VERIFY_IDENTITY:
        ssl["check_hostname"] = False
        ssl["verify_mode"] = None
    return ssl


def get_db_connection():
    ssl = build_db_ssl()
    return pymysql.connect(
        host=config.DB_HOST,
        port=config.DB_PORT,
        user=config.DB_USER,
        password=config.DB_PASSWORD,
        database=config.DB_NAME,
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=5,
        ssl=ssl,
    )


def query_one_numeric(sql: str, params: tuple[Any, ...]) -> dict[str, int | float]:
    """Jalankan SELECT agregasi terparameter dan kembalikan satu baris angka."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone() or {}
        result: dict[str, int | float] = {}
        for k, v in row.items():
            if v is None:
                result[k] = 0
            else:
                f = float(v)
                result[k] = int(f) if f.is_integer() else round(f, 2)
        return result
    finally:
        conn.close()


def query_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Jalankan SELECT terparameter yang mengembalikan banyak baris (termasuk kolom teks)."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return list(cur.fetchall() or [])
    finally:
        conn.close()


def fetch_active_products() -> list[dict[str, Any]]:
    """Ambil katalog produk aktif dari MySQL untuk sinkronisasi normalizer ML."""
    return query_all(
        "SELECT id, sku, name, category FROM products WHERE is_active = 1 ORDER BY id ASC"
    )


def check_date_range(start_date: str, end_date: str) -> None:
    s = datetime.strptime(start_date, "%Y-%m-%d").date()
    e = datetime.strptime(end_date, "%Y-%m-%d").date()
    if s > e or (e - s).days > 366:
        raise ValueError("Rentang tanggal tidak valid (maks 366 hari).")


# Filter tanggal inklusif + hanya transaksi aktif (void tidak dihitung)
WHERE = "t.status = 'active' AND t.created_at >= %s AND t.created_at < DATE_ADD(%s, INTERVAL 1 DAY)"


def make_tools(
    role: str,
    *,
    service=None,
    db_products_fetcher=None,
    numeric_query_fn=None,
) -> list:
    """Bangun daftar tool per request agar hak akses role (Pemilik/Karyawan) ditegakkan."""
    active_service = service or ml_service
    products_fetcher = db_products_fetcher or fetch_active_products
    run_numeric_query = numeric_query_fn or query_one_numeric

    def get_sales_summary(start_date: str, end_date: str) -> dict[str, Any]:
        """Ringkasan penjualan transaksi aktif pada rentang tanggal (YYYY-MM-DD)."""
        check_date_range(start_date, end_date)
        p = (start_date, end_date)
        sales = run_numeric_query(
            f"SELECT COUNT(*) AS total_transactions, COALESCE(SUM(t.total_sales),0) AS total_revenue "
            f"FROM transactions t WHERE {WHERE}",
            p,
        )
        items = run_numeric_query(
            f"SELECT COALESCE(SUM(ti.quantity),0) AS total_items_sold "
            f"FROM transaction_items ti JOIN transactions t ON t.id = ti.transaction_id WHERE {WHERE}",
            p,
        )
        return {"start_date": start_date, "end_date": end_date, **sales, **items}

    def get_profit_summary(start_date: str, end_date: str) -> dict[str, Any]:
        """Ringkasan modal dan keuntungan kotor pada rentang tanggal (YYYY-MM-DD). Hanya Pemilik."""
        if role != "Pemilik":
            return {"error": "Akses ditolak: data keuntungan hanya untuk Pemilik."}
        check_date_range(start_date, end_date)
        r = run_numeric_query(
            f"SELECT COALESCE(SUM(t.total_cost),0) AS total_cost, COALESCE(SUM(t.total_profit),0) AS total_profit "
            f"FROM transactions t WHERE {WHERE}",
            (start_date, end_date),
        )
        return {"start_date": start_date, "end_date": end_date, **r}

    def get_product_summary(product_name: str, start_date: str, end_date: str) -> dict[str, Any]:
        """
        Penjualan, modal, dan keuntungan kotor suatu produk pada rentang tanggal (YYYY-MM-DD).
        Mendukung singkatan/typo lewat model ML normalizer sebelum query SQL.
        Modal dan profit hanya ditampilkan untuk Pemilik.
        """
        check_date_range(start_date, end_date)

        resolved = active_service.resolve_product(
            product_name,
            top_k=3,
            db_fetcher=products_fetcher,
        )

        if resolved["status"] == "ambiguous":
            return {
                "status": "ambiguous",
                "input_query": product_name,
                "message": resolved["message"],
                "candidates": resolved["candidates"],
            }

        if resolved["status"] == "not_found":
            return {
                "status": "not_found",
                "input_query": product_name,
                "message": resolved["message"],
                "suggestions": resolved["candidates"],
            }

        matched_name = resolved["matched_product"]
        base_sql = (
            "SELECT COALESCE(SUM(ti.quantity),0) AS quantity_sold, "
            "COALESCE(SUM(ti.subtotal_sales),0) AS revenue, "
            "COALESCE(SUM(ti.subtotal_cost),0) AS total_cost, "
            "COALESCE(SUM(ti.subtotal_profit),0) AS total_profit "
            "FROM transaction_items ti JOIN transactions t ON t.id = ti.transaction_id "
        )
        # Utamakan exact match terhadap nama produk hasil normalisasi; fallback LIKE jika snapshot berbeda spasi/akhiran
        r = run_numeric_query(
            f"{base_sql} WHERE ti.product_name_snapshot = %s AND {WHERE}",
            (matched_name, start_date, end_date),
        )
        if r.get("quantity_sold", 0) == 0:
            r = run_numeric_query(
                f"{base_sql} WHERE ti.product_name_snapshot LIKE %s AND {WHERE}",
                (f"%{matched_name}%", start_date, end_date),
            )

        if role != "Pemilik":
            r.pop("total_cost", None)
            r.pop("total_profit", None)

        return {
            "status": "matched",
            "input_query": product_name,
            "matched_product": matched_name,
            "match_confidence": resolved["confidence"],
            "catalog_source": resolved["catalog_source"],
            "start_date": start_date,
            "end_date": end_date,
            **r,
        }

    def predict_product_category(product_name: str) -> dict[str, Any]:
        """
        Memprediksi kategori produk dari nama, singkatan, atau typo menggunakan model ML LinearSVC,
        serta mengecek apakah produk serupa sudah terdaftar di katalog toko aktif.
        """
        return active_service.predict_category(
            product_name,
            top_k=3,
            db_fetcher=products_fetcher,
        )

    return [
        get_sales_summary,
        get_profit_summary,
        get_product_summary,
        predict_product_category,
    ]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Muat model .joblib sekali saat startup dan sinkronkan katalog dari MySQL."""
    ml_service.load_models()
    ml_service.sync_catalog_from_db(fetch_active_products, force=True)
    yield


app = FastAPI(title="Marindal AI Service", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str
    role: str = "Karyawan"  # default paling terbatas; backend yang mengirim role dari JWT


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "gemini_model": config.GEMINI_MODEL,
        "gemini_configured": bool(config.GEMINI_API_KEY and config.GEMINI_API_KEY != "isi_api_key_kamu"),
        "ml": ml_service.health_info(),
    }


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, str]:
    client = get_genai_client()
    try:
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=req.message,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(),
                tools=make_tools(req.role),
            ),
        )
        reply = (resp.text or "").strip()
        if not reply:
            reply = "Maaf, saya belum bisa menyusun jawaban dari data yang tersedia. Coba ulangi pertanyaan Anda."
        return {"reply": reply}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Gagal memproses /chat: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Gagal memproses permintaan AI: {exc}",
        ) from exc
