"""Configuration, paths and shared model clients.

Secrets and model names come from environment variables (loaded from `.env` locally, or from
Streamlit secrets when deployed). Nothing is hard-coded.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains knowledge_base/, data/, images/ and evaluation/.
ROOT = Path(os.getenv("TOWER_ROOT") or Path(__file__).absolute().parent.parent)
load_dotenv(ROOT / ".env")

KB_DIR = ROOT / "knowledge_base"
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"
EVAL_DIR = ROOT / "evaluation"
CACHE_DIR = ROOT / ".cache"          # embedding and vision caches (saves API quota on re-runs)
UPLOAD_DIR = CACHE_DIR / "uploads"  # images uploaded through the Streamlit UI

KB_FILES = ["equipment_manual.txt", "troubleshooting_guide.txt", "safety_escalation_sop.txt"]
SITE_REGISTER = DATA_DIR / "site_register.csv"
INCIDENT_HISTORY = DATA_DIR / "incident_history.csv"
ARTIFACT_CATALOGUE = DATA_DIR / "artifact_catalogue.json"


def setting(name: str, default: str | None = None, *aliases: str) -> str | None:
    """Read a setting from the environment (first match among name and aliases)."""
    for key in (name, *aliases):
        value = os.getenv(key)
        if value:
            return value.strip()
    return default


CHAT_MODEL = setting("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite", "MODULE8_CHAT_MODEL")
VISION_MODEL = setting("GEMINI_VISION_MODEL", CHAT_MODEL)
EMBEDDING_MODEL = setting("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001", "MODULE8_EMBEDDING_MODEL")
# "gemini" (API embeddings) or "fastembed" (local open-source BAAI/bge-small-en-v1.5, no API quota).
EMBEDDING_BACKEND = setting("EMBEDDING_BACKEND", "gemini")
LOCAL_EMBEDDING_MODEL = setting("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# Open-source cross-encoder reranker (ONNX via fastembed, ~80 MB, downloaded on first use).
RERANK_MODEL = setting("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# "gemini" (vision model, cross-checked by OCR when Tesseract exists) or "ocr" (Tesseract only).
VISION_BACKEND = setting("VISION_BACKEND", "gemini")

# Agent bounds (bounded execution, as required).
MAX_MODEL_CALLS = int(setting("MAX_MODEL_CALLS", "8"))
MAX_TOOL_CALLS = int(setting("MAX_TOOL_CALLS", "10"))
RETRIEVAL_TOP_K = int(setting("RETRIEVAL_TOP_K", "4"))


def api_key() -> str | None:
    return setting("GOOGLE_API_KEY", None, "GEMINI_API_KEY")


def require_api_key() -> str:
    key = api_key()
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and paste your Gemini API key "
            "(or add it to Streamlit secrets when deployed)."
        )
    return key


@lru_cache(maxsize=None)
def get_chat_model(model: str | None = None):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model or CHAT_MODEL,
        google_api_key=require_api_key(),
        temperature=0,
        max_retries=3,
    )


@lru_cache(maxsize=None)
def get_gemini_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=require_api_key())
