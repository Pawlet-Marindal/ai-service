"""
Layanan ML untuk Marindal AI Service (Pawlet):
- Memuat artefak .joblib (ProductNameNormalizer & Category Classifier) sekali saat startup.
- Auto-sync / fit ulang normalizer ke katalog produk aktif MySQL (products) dengan cache TTL.
- Resolusi nama produk tahan typo/singkatan + disambiguasi Top-3 untuk kasus ambigu.
- Prediksi kategori produk dari teks mentah menggunakan LinearSVC (Tuned).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app import config

# Pastikan root ai-service ada di sys.path agar unpickling `ml.product_normalizer` selalu berhasil
if str(config.AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(config.AI_SERVICE_ROOT))

from ml.product_normalizer import ProductNameNormalizer, clean_product_text

logger = logging.getLogger(__name__)


class PawletMLService:
    """Wrapper thread-safe untuk inferensi ML & sinkronisasi katalog produk MySQL."""

    def __init__(
        self,
        category_model_path: Path = config.CATEGORY_MODEL_PATH,
        normalizer_model_path: Path = config.NORMALIZER_MODEL_PATH,
        high_confidence: float = config.NORMALIZER_HIGH_CONFIDENCE,
        min_confidence: float = config.NORMALIZER_MIN_CONFIDENCE,
        ambiguity_margin: float = config.NORMALIZER_AMBIGUITY_MARGIN,
        sync_ttl_seconds: int = config.CATALOG_SYNC_TTL_SECONDS,
        retry_backoff_seconds: int = config.CATALOG_SYNC_RETRY_SECONDS,
    ) -> None:
        self.category_model_path = Path(category_model_path)
        self.normalizer_model_path = Path(normalizer_model_path)
        self.high_confidence = high_confidence
        self.min_confidence = min_confidence
        self.ambiguity_margin = ambiguity_margin
        self.sync_ttl_seconds = sync_ttl_seconds
        self.retry_backoff_seconds = retry_backoff_seconds

        self._lock = threading.Lock()
        self.category_model: Any = None
        self.base_normalizer: ProductNameNormalizer | None = None
        self.active_normalizer: ProductNameNormalizer | None = None

        self.models_loaded: bool = False
        self.catalog_source: str = "uninitialized"
        self.catalog_size: int = 0
        self.last_sync_monotonic: float = 0.0
        self.last_attempt_monotonic: float = 0.0
        self.last_sync_error: str | None = None
        self._base_params: dict[str, Any] = {
            "char_ngram_range": (2, 3),
            "tfidf_weight": 0.4,
            "expand_abbrev": True,
        }

    def load_models(self) -> None:
        """Muat kedua model .joblib dari disk sekali saat startup."""
        with self._lock:
            if not self.category_model_path.exists():
                raise FileNotFoundError(f"Model kategori tidak ditemukan: {self.category_model_path}")
            if not self.normalizer_model_path.exists():
                raise FileNotFoundError(f"Model normalizer tidak ditemukan: {self.normalizer_model_path}")

            self.category_model = joblib.load(self.category_model_path)
            self.base_normalizer = joblib.load(self.normalizer_model_path)
            self.active_normalizer = self.base_normalizer

            self._base_params = {
                "char_ngram_range": tuple(getattr(self.base_normalizer, "char_ngram_range", (2, 3))),
                "tfidf_weight": float(getattr(self.base_normalizer, "tfidf_weight", 0.4)),
                "expand_abbrev": bool(getattr(self.base_normalizer, "expand_abbrev", True)),
            }

            self.models_loaded = True
            self.catalog_source = "joblib_fallback"
            self.catalog_size = len(getattr(self.base_normalizer, "catalog_names_", []))
            logger.info(
                "Model ML dimuat: category_classifier & product_normalizer (base=%d produk, params=%s)",
                self.catalog_size,
                self._base_params,
            )

    def fit_catalog(self, products: list[dict[str, Any]], source: str = "mysql") -> int:
        """Fit ulang normalizer dengan hyperparameter .joblib pada daftar produk aktif."""
        if not products:
            return 0

        names = [str(p["name"]).strip() for p in products if str(p.get("name", "")).strip()]
        if not names:
            return 0

        ids = [
            str(p.get("sku") or p.get("id") or f"DB-{i + 1:03d}")
            for i, p in enumerate(products)
            if str(p.get("name", "")).strip()
        ]
        categories = [
            str(p.get("category") or "")
            for p in products
            if str(p.get("name", "")).strip()
        ]

        fresh = ProductNameNormalizer(
            char_ngram_range=self._base_params["char_ngram_range"],
            tfidf_weight=self._base_params["tfidf_weight"],
            expand_abbrev=self._base_params["expand_abbrev"],
            min_confidence=self.min_confidence,
        )
        fresh.fit(names, product_ids=ids, categories=categories)

        with self._lock:
            self.active_normalizer = fresh
            self.catalog_source = source
            self.catalog_size = len(names)
            now = time.monotonic()
            self.last_sync_monotonic = now
            self.last_attempt_monotonic = now
            self.last_sync_error = None

        logger.info("Katalog normalizer disinkronkan dari %s (%d produk aktif)", source, len(names))
        return len(names)

    def sync_catalog_from_db(
        self,
        db_fetcher: Callable[[], list[dict[str, Any]]],
        force: bool = False,
    ) -> bool:
        """Sinkronkan katalog normalizer dari tabel products MySQL dengan TTL cache."""
        if not self.models_loaded:
            self.load_models()

        now = time.monotonic()
        if not force:
            if self.catalog_source == "mysql" and (now - self.last_sync_monotonic) < self.sync_ttl_seconds:
                return True
            if self.last_attempt_monotonic and (now - self.last_attempt_monotonic) < self.retry_backoff_seconds:
                return self.catalog_source == "mysql"

        self.last_attempt_monotonic = now
        try:
            rows = db_fetcher()
            if rows:
                self.fit_catalog(rows, source="mysql")
                return True
            self.last_sync_error = "Tabel products aktif kosong; memakai katalog fallback .joblib."
            logger.warning(self.last_sync_error)
            return False
        except Exception as exc:
            self.last_sync_error = str(exc)
            logger.warning("Gagal sinkronisasi katalog dari MySQL (pakai fallback %s): %s", self.catalog_source, exc)
            return False

    def resolve_product(
        self,
        query: str,
        top_k: int = 3,
        db_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """
        Mencocokkan nama produk input pengguna ke katalog aktif.
        Mengembalikan status:
        - 'matched'   : confidence tinggi & tidak ambigu -> aman untuk query SQL langsung
        - 'ambiguous' : cocok ke beberapa varian atau confidence sedang -> kembalikan Top-K kandidat
        - 'not_found' : confidence di bawah batas minimal -> kembalikan saran terdekat (jika ada)
        """
        if not self.models_loaded:
            self.load_models()
        if db_fetcher is not None:
            self.sync_catalog_from_db(db_fetcher, force=False)

        norm = self.active_normalizer
        if norm is None or not getattr(norm, "catalog_names_", None):
            return {
                "status": "not_found",
                "input_query": query,
                "matched_product": None,
                "confidence": 0.0,
                "catalog_source": self.catalog_source,
                "candidates": [],
                "message": "Katalog produk belum tersedia.",
            }

        raw_query = str(query or "").strip()
        if not raw_query:
            return {
                "status": "not_found",
                "input_query": raw_query,
                "matched_product": None,
                "confidence": 0.0,
                "catalog_source": self.catalog_source,
                "candidates": [],
                "message": "Nama produk tidak boleh kosong.",
            }

        q_clean = clean_product_text(raw_query, expand_abbrev=norm.expand_abbrev)
        scores = norm.score_matrix([raw_query])[0]
        k = min(top_k, len(norm.catalog_names_))
        ranked_idx = np.argsort(-scores)

        def build_candidate(idx: int, score_override: float | None = None) -> dict[str, Any]:
            sc = float(scores[idx]) if score_override is None else float(score_override)
            return {
                "id_produk": norm.product_ids_[idx],
                "nama_standar": norm.catalog_names_[idx],
                "kategori": norm.categories_[idx],
                "confidence": round(sc, 4),
            }

        # 1. Cek exact match (setelah cleaning) — mis. "Bolt" cocok persis ke "Bolt" walau ada "Bolt Kitten"
        exact_matches = [i for i, c in enumerate(norm.catalog_clean_) if c == q_clean]
        if len(exact_matches) == 1:
            idx = exact_matches[0]
            top_candidates = [build_candidate(int(j)) for j in ranked_idx[:k]]
            return {
                "status": "matched",
                "input_query": raw_query,
                "matched_product": norm.catalog_names_[idx],
                "matched_id": norm.product_ids_[idx],
                "matched_category": norm.categories_[idx],
                "confidence": 1.0,
                "catalog_source": self.catalog_source,
                "candidates": top_candidates,
            }

        # 2. Cek apakah query menjadi substring persis di LEBIH DARI 1 produk (mis. "whiskas" atau "rc kitten")
        if len(q_clean) >= 3:
            substr_indices = [i for i, c in enumerate(norm.catalog_clean_) if q_clean in c]
            if len(substr_indices) > 1:
                substr_sorted = sorted(substr_indices, key=lambda i: float(scores[i]), reverse=True)
                candidates = [build_candidate(i) for i in substr_sorted[:k]]
                return {
                    "status": "ambiguous",
                    "input_query": raw_query,
                    "matched_product": None,
                    "confidence": candidates[0]["confidence"],
                    "catalog_source": self.catalog_source,
                    "candidates": candidates,
                    "message": (
                        f"Ditemukan {len(substr_indices)} produk yang cocok dengan '{raw_query}'. "
                        "Mohon sebutkan produk spesifik dari daftar kandidat."
                    ),
                }

        # 3. Evaluasi skor Top-1 vs Top-2
        top_candidates = [build_candidate(int(j)) for j in ranked_idx[:k]]
        top1_score = top_candidates[0]["confidence"]
        top2_score = top_candidates[1]["confidence"] if len(top_candidates) > 1 else 0.0
        margin = top1_score - top2_score

        if top1_score >= self.high_confidence and (len(top_candidates) == 1 or margin >= self.ambiguity_margin):
            best = top_candidates[0]
            return {
                "status": "matched",
                "input_query": raw_query,
                "matched_product": best["nama_standar"],
                "matched_id": best["id_produk"],
                "matched_category": best["kategori"],
                "confidence": best["confidence"],
                "catalog_source": self.catalog_source,
                "candidates": top_candidates,
            }

        if top1_score >= self.min_confidence:
            return {
                "status": "ambiguous",
                "input_query": raw_query,
                "matched_product": None,
                "confidence": top1_score,
                "catalog_source": self.catalog_source,
                "candidates": top_candidates,
                "message": (
                    f"Nama produk '{raw_query}' kurang spesifik atau mirip dengan beberapa produk. "
                    "Mohon konfirmasi maksud produk dari kandidat berikut."
                ),
            }

        # 4. Tidak ditemukan (di bawah min_confidence)
        suggestions = [c for c in top_candidates if c["confidence"] >= 0.15]
        return {
            "status": "not_found",
            "input_query": raw_query,
            "matched_product": None,
            "confidence": top1_score,
            "catalog_source": self.catalog_source,
            "candidates": suggestions,
            "message": f"Produk '{raw_query}' tidak ditemukan di katalog aktif.",
        }

    def predict_category(
        self,
        product_name: str,
        top_k: int = 3,
        db_fetcher: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Memprediksi kategori produk dari teks menggunakan model LinearSVC (.joblib)."""
        if not self.models_loaded:
            self.load_models()

        raw_name = str(product_name or "").strip()
        if not raw_name:
            return {"error": "Nama produk tidak boleh kosong."}

        predicted = str(self.category_model.predict([raw_name])[0])
        top_categories: list[dict[str, Any]] = []
        confidence = 1.0

        # Hitung skor relatif dari decision_function LinearSVC (softmax terkalibrasi secara lokal)
        if hasattr(self.category_model, "decision_function"):
            raw_scores = np.asarray(self.category_model.decision_function([raw_name])[0], dtype=float)
            classes = [str(c) for c in self.category_model.classes_]
            shifted = raw_scores - np.max(raw_scores)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            ranked = np.argsort(-probs)[: min(top_k, len(classes))]
            top_categories = [
                {"kategori": classes[i], "skor_relatif": round(float(probs[i]), 4)}
                for i in ranked
            ]
            confidence = top_categories[0]["skor_relatif"]

        # Cek juga apakah produk serupa sudah ada di katalog aktif (untuk konsistensi data toko)
        catalog_check = self.resolve_product(raw_name, top_k=3, db_fetcher=db_fetcher)
        existing_match = None
        if catalog_check["status"] == "matched":
            existing_match = {
                "nama_produk_katalog": catalog_check["matched_product"],
                "kategori_katalog": catalog_check.get("matched_category", ""),
                "sumber_katalog": catalog_check["catalog_source"],
                "confidence": catalog_check["confidence"],
            }

        return {
            "input_produk": raw_name,
            "teks_bersih": clean_product_text(raw_name, expand_abbrev=True),
            "prediksi_kategori_ml": predicted,
            "skor_relatif": confidence,
            "top_k_kategori": top_categories,
            "kecocokan_katalog_aktif": existing_match,
        }

    def health_info(self) -> dict[str, Any]:
        return {
            "models_loaded": self.models_loaded,
            "catalog_source": self.catalog_source,
            "catalog_size": self.catalog_size,
            "normalizer_params": self._base_params,
            "thresholds": {
                "high_confidence": self.high_confidence,
                "min_confidence": self.min_confidence,
                "ambiguity_margin": self.ambiguity_margin,
            },
            "last_sync_error": self.last_sync_error,
        }


# Singleton instance yang dipakai oleh FastAPI app
ml_service = PawletMLService()
