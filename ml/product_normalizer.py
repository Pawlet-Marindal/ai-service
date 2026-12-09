"""
Modul preprocessing teks dan normalizer nama produk untuk Pawlet (Marindal Petshop).
Ditempatkan di modul terpisah (bukan __main__ notebook) agar artefak .joblib
dapat dimuat ulang dengan aman oleh notebook, skrip uji, maupun FastAPI ai-service.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Kamus singkatan domain petshop & satuan umum (bukan kamus typo manual, agar evaluasi typo tetap objektif)
DEFAULT_ABBREVIATIONS: dict[str, str] = {
    "cc": "cat choize",
    "rc": "royal canin",
    "jr": "junior",
    "gr": "g",
    "kg": "kg",
}


def clean_product_text(text: Any, expand_abbrev: bool = True) -> str:
    """Membersihkan teks nama produk: lowercase, normalisasi spasi/tanda baca, opsional ekspansi singkatan."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower().strip()
    # Pisahkan angka yang menempel dengan satuan (mis. 500gr -> 500 gr, 10l -> 10 l)
    s = re.sub(r"(\d)(gr|kg|ml|g|l)\b", r"\1 \2", s)
    # Ganti tanda hubung & tanda baca selain koma desimal menjadi spasi
    s = re.sub(r"[/\-_()]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    if expand_abbrev:
        tokens = s.split()
        expanded = [DEFAULT_ABBREVIATIONS.get(tok, tok) for tok in tokens]
        s = " ".join(expanded)
    return s


class ProductTextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer untuk preprocessing teks nama produk dalam Pipeline."""

    def __init__(self, expand_abbrev: bool = True):
        self.expand_abbrev = expand_abbrev

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_product_text(item, expand_abbrev=self.expand_abbrev) for item in X]


class ProductNameNormalizer(BaseEstimator):
    """
    Model hybrid (TF-IDF Character N-gram + Fuzzy SequenceMatcher) untuk
    memetakan tulisan tangan / singkatan / typo ke nama produk baku (Master_Produk).
    """

    def __init__(
        self,
        char_ngram_range: tuple[int, int] = (2, 4),
        tfidf_weight: float = 0.6,
        expand_abbrev: bool = True,
        min_confidence: float = 0.35,
    ):
        self.char_ngram_range = char_ngram_range
        self.tfidf_weight = tfidf_weight
        self.expand_abbrev = expand_abbrev
        self.min_confidence = min_confidence

    def fit(self, catalog_names, product_ids=None, categories=None):
        self.catalog_names_ = [str(n).strip() for n in catalog_names]
        self.product_ids_ = (
            [str(pid) for pid in product_ids]
            if product_ids is not None
            else [f"P{i+1:03d}" for i in range(len(self.catalog_names_))]
        )
        self.categories_ = (
            [str(c) for c in categories]
            if categories is not None
            else ["" for _ in self.catalog_names_]
        )
        self.catalog_clean_ = [
            clean_product_text(n, expand_abbrev=self.expand_abbrev) for n in self.catalog_names_
        ]
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.char_ngram_range,
            sublinear_tf=True,
        )
        self.catalog_matrix_ = self.vectorizer_.fit_transform(self.catalog_clean_)
        return self

    def score_matrix(self, queries) -> np.ndarray:
        q_clean = [clean_product_text(q, expand_abbrev=self.expand_abbrev) for q in queries]
        sim_tfidf = cosine_similarity(self.vectorizer_.transform(q_clean), self.catalog_matrix_)
        sim_fuzzy = np.array(
            [[SequenceMatcher(None, q, c).ratio() for c in self.catalog_clean_] for q in q_clean]
        )
        w = float(self.tfidf_weight)
        return w * sim_tfidf + (1.0 - w) * sim_fuzzy

    def predict(self, queries) -> list[str]:
        scores = self.score_matrix(queries)
        best_idx = np.argmax(scores, axis=1)
        return [self.catalog_names_[i] for i in best_idx]

    def predict_top_k(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        scores = self.score_matrix([query])[0]
        ranked_idx = np.argsort(-scores)[:k]
        results = []
        for idx in ranked_idx:
            score = float(scores[idx])
            results.append(
                {
                    "id_produk": self.product_ids_[idx],
                    "nama_standar": self.catalog_names_[idx],
                    "kategori": self.categories_[idx],
                    "confidence": round(score, 4),
                    "is_confident": score >= self.min_confidence,
                }
            )
        return results
