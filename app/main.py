import os
from datetime import date, datetime

import pymysql
from dotenv import load_dotenv
from fastapi import FastAPI
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM = f"""Kamu asisten Pawlet untuk Marindal Petshop. Hari ini {date.today()}.
Aturan:
- Angka bisnis toko (penjualan, modal, profit, produk) HARUS dari tool. Jangan mengarang.
- Jika tool menolak atau datanya tidak ada, sampaikan apa adanya.
- Profit = keuntungan kotor, bukan laba bersih.
- Pertanyaan umum di luar data toko boleh dijawab dengan pengetahuan umum. Jika tidak yakin atau infonya bisa sudah berubah, katakan begitu.
- Jawab singkat dalam bahasa Indonesia."""

def query(sql: str, params: tuple) -> dict:
    """Jalankan SELECT (parameterized), kembalikan satu baris sebagai dict angka."""
    conn = pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "3306")),
        user=os.environ["DB_USER"], password=os.getenv("DB_PASSWORD", ""),
        database=os.environ["DB_NAME"], cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        return {k: (int(v) if float(v).is_integer() else float(v)) for k, v in row.items()}
    finally:
        conn.close()


def check(start_date: str, end_date: str):
    s = datetime.strptime(start_date, "%Y-%m-%d").date()
    e = datetime.strptime(end_date, "%Y-%m-%d").date()
    if s > e or (e - s).days > 366:
        raise ValueError("Rentang tanggal tidak valid (maks 366 hari).")


# Filter tanggal inklusif + hanya transaksi aktif (void tidak dihitung)
WHERE = "t.status = 'active' AND t.created_at >= %s AND t.created_at < DATE_ADD(%s, INTERVAL 1 DAY)"


def make_tools(role: str):
    """Tool dibuat per request supaya role (Pemilik/Karyawan) bisa dicek."""

    def get_sales_summary(start_date: str, end_date: str) -> dict:
        """Ringkasan penjualan transaksi aktif pada rentang tanggal (YYYY-MM-DD)."""
        check(start_date, end_date)
        p = (start_date, end_date)
        sales = query(f"SELECT COUNT(*) AS total_transactions, COALESCE(SUM(t.total_sales),0) AS total_revenue FROM transactions t WHERE {WHERE}", p)
        items = query(f"SELECT COALESCE(SUM(ti.quantity),0) AS total_items_sold FROM transaction_items ti JOIN transactions t ON t.id = ti.transaction_id WHERE {WHERE}", p)
        return {"start_date": start_date, "end_date": end_date, **sales, **items}

    def get_profit_summary(start_date: str, end_date: str) -> dict:
        """Ringkasan modal dan keuntungan kotor pada rentang tanggal (YYYY-MM-DD). Hanya Pemilik."""
        if role != "Pemilik":
            return {"error": "Akses ditolak: data keuntungan hanya untuk Pemilik."}
        check(start_date, end_date)
        r = query(f"SELECT COALESCE(SUM(t.total_cost),0) AS total_cost, COALESCE(SUM(t.total_profit),0) AS total_profit FROM transactions t WHERE {WHERE}", (start_date, end_date))
        return {"start_date": start_date, "end_date": end_date, **r}

    def get_product_summary(product_name: str, start_date: str, end_date: str) -> dict:
        """Penjualan, modal, dan keuntungan kotor suatu produk (cari lewat nama, mis. 'Whiskas') pada rentang tanggal (YYYY-MM-DD)."""
        check(start_date, end_date)
        r = query(
            "SELECT COALESCE(SUM(ti.quantity),0) AS quantity_sold, COALESCE(SUM(ti.subtotal_sales),0) AS revenue, "
            "COALESCE(SUM(ti.subtotal_cost),0) AS total_cost, COALESCE(SUM(ti.subtotal_profit),0) AS total_profit "
            f"FROM transaction_items ti JOIN transactions t ON t.id = ti.transaction_id "
            f"WHERE ti.product_name_snapshot LIKE %s AND {WHERE}",
            (f"%{product_name}%", start_date, end_date),
        )
        if role != "Pemilik":  # modal dan profit hanya untuk Pemilik
            r.pop("total_cost"); r.pop("total_profit")
        return {"product": product_name, "start_date": start_date, "end_date": end_date, **r}


app = FastAPI(title="Marindal AI Service")


class ChatRequest(BaseModel):
    message: str
    role: str = "Karyawan"  # default paling terbatas; backend yang mengirim role dari JWT


@app.post("/chat")
def chat(req: ChatRequest):
    resp = client.models.generate_content(
        model=MODEL,
        contents=req.message,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, tools=make_tools(req.role)),
    )
    return {"reply": resp.text}
