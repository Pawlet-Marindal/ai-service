"""
Uji integrasi model ML (.joblib), auto-sync katalog, disambiguasi Top-3,
prediksi kategori, dan RBAC tool chatbot Marindal AI Service (tanpa kuota Gemini).

Jalankan dari folder ai-service:
    ./venv/bin/python -m unittest tests/test_ml_integration.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.main import make_tools
from app.ml_service import PawletMLService

# Sampel produk sesuai backend/database/seed.js
SEED_PRODUCTS = [
    {"id": 1, "sku": "PRD-001", "name": "Whiskas Tuna Salmon", "category": "Makanan Kucing"},
    {"id": 2, "sku": "PRD-002", "name": "Whiskas Adult Ocean Fish 1,1 kg", "category": "Makanan Kucing"},
    {"id": 3, "sku": "PRD-003", "name": "Royal Canin Kitten 2 kg", "category": "Makanan Kucing"},
    {"id": 4, "sku": "PRD-004", "name": "Me-O Creamy Treats", "category": "Makanan Kucing"},
    {"id": 5, "sku": "PRD-005", "name": "Pasir Gumpal Bentonite 10L", "category": "Perawatan Kucing"},
    {"id": 6, "sku": "PRD-006", "name": "Royal Canin Maxi Adult 4kg", "category": "Makanan Anjing"},
]


class TestPawletMLIntegration(unittest.TestCase):
    def setUp(self):
        self.svc = PawletMLService(sync_ttl_seconds=300, retry_backoff_seconds=1)
        self.svc.load_models()

    def test_models_loaded_from_bundled_joblib(self):
        self.assertTrue(self.svc.models_loaded)
        self.assertEqual(self.svc.catalog_source, "joblib_fallback")
        self.assertEqual(self.svc.catalog_size, 79)

    def test_sync_catalog_from_db_and_typo_resolution(self):
        synced = self.svc.sync_catalog_from_db(lambda: SEED_PRODUCTS, force=True)
        self.assertTrue(synced)
        self.assertEqual(self.svc.catalog_source, "mysql")
        self.assertEqual(self.svc.catalog_size, len(SEED_PRODUCTS))

        # Typo & singkatan jelas harus cocok ke nama produk MySQL
        res1 = self.svc.resolve_product("whistas tuna")
        self.assertEqual(res1["status"], "matched")
        self.assertEqual(res1["matched_product"], "Whiskas Tuna Salmon")

        res2 = self.svc.resolve_product("rc maxi 4kg")
        self.assertEqual(res2["status"], "matched")
        self.assertEqual(res2["matched_product"], "Royal Canin Maxi Adult 4kg")

        res3 = self.svc.resolve_product("pasir 10l")
        self.assertEqual(res3["status"], "matched")
        self.assertEqual(res3["matched_product"], "Pasir Gumpal Bentonite 10L")

        res4 = self.svc.resolve_product("rc kitten")
        self.assertEqual(res4["status"], "matched")
        self.assertEqual(res4["matched_product"], "Royal Canin Kitten 2 kg")

    def test_ambiguous_query_returns_candidates_without_guessing(self):
        self.svc.sync_catalog_from_db(lambda: SEED_PRODUCTS, force=True)

        # "whiskas" cocok dengan 2 varian Whiskas di SEED_PRODUCTS -> harus ambiguous
        res = self.svc.resolve_product("whiskas")
        self.assertEqual(res["status"], "ambiguous")
        self.assertIsNone(res["matched_product"])
        candidate_names = [c["nama_standar"] for c in res["candidates"]]
        self.assertIn("Whiskas Tuna Salmon", candidate_names)
        self.assertIn("Whiskas Adult Ocean Fish 1,1 kg", candidate_names)

    def test_ambiguous_query_on_79_product_excel_catalog(self):
        # Pada katalog base 79 produk, "rc kitten" cocok ke 3 varian Royal Canin Kitten
        res = self.svc.resolve_product("rc kitten")
        self.assertEqual(res["status"], "ambiguous")
        self.assertGreaterEqual(len(res["candidates"]), 2)
        for c in res["candidates"]:
            self.assertIn("Royal Canin Kitten", c["nama_standar"])

    def test_not_found_query(self):
        self.svc.sync_catalog_from_db(lambda: SEED_PRODUCTS, force=True)
        res = self.svc.resolve_product("sepatu olahraga adidas")
        self.assertEqual(res["status"], "not_found")
        self.assertIsNone(res["matched_product"])

    def test_db_failure_falls_back_gracefully_to_joblib(self):
        def failing_db():
            raise ConnectionError("MySQL down")

        synced = self.svc.sync_catalog_from_db(failing_db, force=True)
        self.assertFalse(synced)
        self.assertEqual(self.svc.catalog_source, "joblib_fallback")
        self.assertEqual(self.svc.catalog_size, 79)
        self.assertIn("MySQL down", self.svc.last_sync_error or "")

        # Normalizer tetap bekerja dengan katalog 79 produk Excel
        res = self.svc.resolve_product("cc adul")
        self.assertEqual(res["status"], "matched")
        self.assertEqual(res["matched_product"], "Cat Choize Adult")

    def test_category_classifier_predictions(self):
        self.svc.sync_catalog_from_db(lambda: SEED_PRODUCTS, force=True)
        cases = [
            ("cc adul", "Makanan Kering Kucing"),
            ("whistas pouch", "Makanan Basah Kucing (Pouch)"),
            ("pasir 25l", "Pasir Kucing"),
            ("bolt dog", "Makanan Anjing"),
        ]
        for query, expected_cat in cases:
            out = self.svc.predict_category(query)
            self.assertEqual(out["prediksi_kategori_ml"], expected_cat, f"Failed for '{query}'")
            self.assertGreater(len(out["top_k_kategori"]), 0)

    def test_make_tools_returns_all_tools_and_enforces_rbac(self):
        sql_calls = []

        def fake_numeric_query(sql, params):
            sql_calls.append((sql, params))
            if "quantity_sold" in sql:
                return {"quantity_sold": 12, "revenue": 744000, "total_cost": 624000, "total_profit": 120000}
            if "total_profit" in sql:
                return {"total_cost": 5000000, "total_profit": 1000000}
            return {"total_transactions": 10, "total_revenue": 6000000, "total_items_sold": 25}

        # 1. Role Karyawan
        tools_karyawan = make_tools(
            "Karyawan",
            service=self.svc,
            db_products_fetcher=lambda: SEED_PRODUCTS,
            numeric_query_fn=fake_numeric_query,
        )
        self.assertEqual(len(tools_karyawan), 4)
        t_map_k = {fn.__name__: fn for fn in tools_karyawan}

        # Profit ditolak untuk Karyawan
        profit_k = t_map_k["get_profit_summary"]("2026-11-01", "2026-11-30")
        self.assertIn("error", profit_k)

        # Produk tahan typo jalan, tapi total_cost & total_profit disembunyikan untuk Karyawan
        prod_k = t_map_k["get_product_summary"]("whistas tuna", "2026-11-01", "2026-11-30")
        self.assertEqual(prod_k["status"], "matched")
        self.assertEqual(prod_k["matched_product"], "Whiskas Tuna Salmon")
        self.assertEqual(prod_k["quantity_sold"], 12)
        self.assertNotIn("total_cost", prod_k)
        self.assertNotIn("total_profit", prod_k)

        # Kasus ambigu TIDAK boleh memicu query SQL tambahan
        calls_before = len(sql_calls)
        ambig = t_map_k["get_product_summary"]("whiskas", "2026-11-01", "2026-11-30")
        self.assertEqual(ambig["status"], "ambiguous")
        self.assertEqual(len(sql_calls), calls_before)

        # Tool kategori bisa diakses Karyawan
        cat_k = t_map_k["predict_product_category"]("cc adul")
        self.assertEqual(cat_k["prediksi_kategori_ml"], "Makanan Kering Kucing")

        # 2. Role Pemilik
        tools_pemilik = make_tools(
            "Pemilik",
            service=self.svc,
            db_products_fetcher=lambda: SEED_PRODUCTS,
            numeric_query_fn=fake_numeric_query,
        )
        t_map_p = {fn.__name__: fn for fn in tools_pemilik}
        profit_p = t_map_p["get_profit_summary"]("2026-11-01", "2026-11-30")
        self.assertEqual(profit_p["total_profit"], 1000000)

        prod_p = t_map_p["get_product_summary"]("whistas tuna", "2026-11-01", "2026-11-30")
        self.assertEqual(prod_p["total_cost"], 624000)
        self.assertEqual(prod_p["total_profit"], 120000)


if __name__ == "__main__":
    unittest.main()
