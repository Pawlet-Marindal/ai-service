"""Konfigurasi terpusat untuk Marindal AI Service (Pawlet)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(AI_SERVICE_ROOT / ".env")

# Gemini
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

# MySQL (pawlet_db)
DB_HOST: str = os.getenv("DB_HOST", "127.0.0.1")
DB_PORT: int = int(os.getenv("DB_PORT", "3306"))
DB_USER: str = os.getenv("DB_USER", "root")
DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
DB_NAME: str = os.getenv("DB_NAME", "pawlet_db")

# Artefak ML (.joblib) — tersimpan mandiri di dalam repo ai-service/ml/models/
MODELS_DIR: Path = Path(os.getenv("ML_MODELS_DIR", str(AI_SERVICE_ROOT / "ml" / "models")))
CATEGORY_MODEL_PATH: Path = MODELS_DIR / "category_classifier_pawlet.joblib"
NORMALIZER_MODEL_PATH: Path = MODELS_DIR / "product_normalizer_pawlet.joblib"

# Parameter Normalizer & Sinkronisasi Katalog MySQL
NORMALIZER_HIGH_CONFIDENCE: float = float(os.getenv("NORMALIZER_HIGH_CONFIDENCE", "0.55"))
NORMALIZER_MIN_CONFIDENCE: float = float(os.getenv("NORMALIZER_MIN_CONFIDENCE", "0.35"))
NORMALIZER_AMBIGUITY_MARGIN: float = float(os.getenv("NORMALIZER_AMBIGUITY_MARGIN", "0.05"))
CATALOG_SYNC_TTL_SECONDS: int = int(os.getenv("CATALOG_SYNC_TTL_SECONDS", "300"))
CATALOG_SYNC_RETRY_SECONDS: int = int(os.getenv("CATALOG_SYNC_RETRY_SECONDS", "15"))
