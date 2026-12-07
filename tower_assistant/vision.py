"""Multimodal processing: read panel photos / reference diagrams.

* Primary reader: Gemini vision with a structured (Pydantic) output schema.
* Cross-check / fallback: Tesseract OCR (open source) when it is installed.
* File access is restricted to the artifact catalogue (plus images uploaded through the UI).
* Results are cached by file hash so re-runs do not spend API quota.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from . import config
from .knowledge import find_codes, find_models

ARTIFACT_ID_RE = re.compile(r"^(PANEL|DIAG)-\d{3}$|^UPLOAD-[0-9a-f]{8}$")


# ---------------------------------------------------------------------------------------------
# Artifact catalogue and path validation
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_catalogue() -> dict[str, dict]:
    entries = json.loads(config.ARTIFACT_CATALOGUE.read_text(encoding="utf-8"))
    return {e["artifact_id"]: e for e in entries}


_UPLOADS: dict[str, dict] = {}


def register_upload(data: bytes, suffix: str = ".png", site_id: str | None = None) -> str:
    """Save an uploaded image under .cache/uploads and add it to the allow-list. Returns its ID."""
    if suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("Only PNG, JPEG or WEBP images are accepted.")
    digest = hashlib.sha256(data).hexdigest()[:8]
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UPLOAD_DIR / f"upload_{digest}{suffix.lower()}"
    path.write_bytes(data)
    artifact_id = f"UPLOAD-{digest}"
    _UPLOADS[artifact_id] = {
        "artifact_id": artifact_id, "category": "field_panel", "equipment_model": None,
        "description": "Image uploaded by the user through the assistant UI", "tags": ["user upload"],
        "file_path": str(path.relative_to(config.ROOT)).replace("\\", "/"), "site_id": site_id,
        "source_type": "user_upload",
    }
    return artifact_id


def resolve_artifact(ref: str) -> tuple[dict, Path]:
    """Validate an artifact ID *or* relative path and return (catalogue entry, absolute path).

    Only files listed in the catalogue (or registered uploads) can be opened. Anything else,
    including '../.env' style paths, raises ValueError.
    """
    ref = (ref or "").strip().replace("\\", "/")
    entries = {**load_catalogue(), **_UPLOADS}
    entry = {k.upper(): v for k, v in entries.items()}.get(ref.upper())
    if entry is None:
        by_path = {e["file_path"]: e for e in entries.values()}
        entry = by_path.get(ref.lstrip("./"))
    if entry is None:
        raise ValueError(f"'{ref}' is not a known artifact ID or catalogued image path. "
                         f"Allowed IDs: {', '.join(sorted(entries))}.")
    path = (config.ROOT / entry["file_path"]).resolve()
    allowed_roots = [config.IMAGES_DIR.resolve(), config.UPLOAD_DIR.resolve()]
    if not any(path.is_relative_to(root) for root in allowed_roots) or not path.is_file():
        raise ValueError(f"Artifact file for {entry['artifact_id']} is missing or outside the allowed folders.")
    return entry, path


# ---------------------------------------------------------------------------------------------
# OCR (Tesseract) - optional
# ---------------------------------------------------------------------------------------------
def tesseract_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None or bool(config.setting("TESSERACT_CMD"))


def ocr_read(path: Path) -> dict | None:
    """Return raw OCR text plus fields parsed from it, or None if Tesseract is unavailable."""
    if not tesseract_available():
        return None
    import pytesseract
    from PIL import Image

    if config.setting("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = config.setting("TESSERACT_CMD")
    text = pytesseract.image_to_string(Image.open(path))
    # OCR often reads the digit 0 as the letter O inside identifiers (e.g. 'KHI-O12').
    fixed = re.sub(r"(?<=[-\d])O|O(?=\d)", "0", text)
    value = re.search(r"\b(TEMP(?:ERATURE)?|HUMIDITY|SUPPLY(?: STATUS)?|COOLING)\s*:\s*([^\n]+)", fixed, re.I)
    site = re.search(r"Reported site:\s*([A-Z]{3}-\d{3})", fixed)
    codes = [c for c in find_codes(fixed.split("WARNING", 1)[-1])] if "WARNING" in fixed else []
    return {
        "raw_text": " | ".join(line.strip() for line in text.splitlines() if line.strip()),
        "model_label": (find_models(fixed) or [None])[0],
        "warning_code": codes[0] if codes else None,
        "measured_label": value.group(1).upper() if value else None,
        "measured_value": value.group(2).strip() if value else None,
        "reported_site": site.group(1) if site else None,
    }


# ---------------------------------------------------------------------------------------------
# Gemini vision
# ---------------------------------------------------------------------------------------------
class PanelReading(BaseModel):
    """What is literally visible on a field panel capture."""
    readable: bool = Field(description="False if the display cannot be read reliably")
    artifact_label: str | None = Field(None, description="Artifact label printed on the image, e.g. PANEL-001")
    model_label: str | None = Field(None, description="Equipment model printed on the panel, e.g. NS-200")
    warning_code: str | None = Field(None, description="Warning code exactly as displayed, e.g. A-17")
    measured_label: str | None = Field(None, description="Label of the measured-value field, e.g. TEMP")
    measured_value: str | None = Field(None, description="Measured value exactly as displayed incl. unit; '--' if blank")
    indicator: str | None = Field(None, description="Indicator light colour and label, e.g. 'amber ADVISORY'")
    reported_site: str | None = Field(None, description="Site ID printed on the capture, if any")
    notes: str | None = Field(None, description="Anything unreadable or ambiguous")


class DiagramReading(BaseModel):
    """What a labelled reference diagram shows."""
    model_label: str | None = Field(None, description="Model the diagram is for")
    labelled_fields: list[str] = Field(default_factory=list,
                                       description="Each callout label and what it points to, e.g. 'Measured value -> HUMIDITY field'")
    display_contents: str | None = Field(None, description="Text shown on the diagram's display, e.g. 'WARNING: -- / HUMIDITY --'")
    diagram_label: str | None = Field(None, description="Footer label, e.g. 'DIAG-002 | Reference only'")


PANEL_PROMPT = (
    "You are reading a SIMULATED equipment panel photo for a training exercise. Transcribe only what is "
    "literally visible: model label, warning code, measured-value label and value (with unit), indicator, "
    "artifact label and reported site. Do not interpret, diagnose or guess; use null for anything not visible "
    "and set readable=false if the display is unreadable. Similar-looking codes (A-17 vs A-71) must be copied exactly."
)
DIAGRAM_PROMPT = (
    "This is a labelled REFERENCE diagram of an equipment panel (training material, not a live photo). "
    "List each callout label and the panel element it points to, the model shown and the text on the display. "
    "Describe only what is drawn; do not give operating instructions."
)


def _vision_cache() -> tuple[Path, dict]:
    path = config.CACHE_DIR / f"vision_{re.sub(r'[^a-zA-Z0-9]+', '_', config.VISION_MODEL)}.json"
    return path, (json.loads(path.read_text()) if path.exists() else {})


def gemini_read(path: Path, category: str) -> dict:
    from langchain_core.messages import HumanMessage

    cache_path, cache = _vision_cache()
    key = f"{category}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
    if key in cache:
        return cache[key]
    schema, prompt = (DiagramReading, DIAGRAM_PROMPT) if category == "reference_diagram" else (PanelReading, PANEL_PROMPT)
    mime = {"jpg": "jpeg"}.get(path.suffix.lstrip(".").lower(), path.suffix.lstrip(".").lower())
    image_b64 = base64.b64encode(path.read_bytes()).decode()
    model = config.get_chat_model(config.VISION_MODEL).with_structured_output(schema)
    result = model.invoke([HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{image_b64}"}},
    ])])
    data = result.model_dump()
    cache[key] = data
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1))
    return data


def _norm(value) -> str:
    return re.sub(r"[^A-Z0-9%]", "", str(value or "").upper().replace("O", "0"))


def analyze_artifact(ref: str) -> dict:
    """Read an artifact and return a JSON-serialisable evidence record."""
    entry, path = resolve_artifact(ref)
    category = entry["category"]
    ocr = ocr_read(path)
    reading, method, error = None, None, None
    if config.VISION_BACKEND != "ocr":
        try:
            reading, method = gemini_read(path, category), f"gemini_vision ({config.VISION_MODEL})"
        except Exception as exc:  # quota, network... fall back to OCR if possible
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
    if reading is None and ocr is not None:
        reading = {k: v for k, v in ocr.items() if k != "raw_text"}
        if category == "reference_diagram":
            reading = {"model_label": ocr["model_label"], "ocr_text": ocr["raw_text"]}
        method = "tesseract_ocr"
    if reading is None:
        return {"artifact_id": entry["artifact_id"], "error": f"Image could not be read ({error or 'no reader available'})."}

    record = {
        "artifact_id": entry["artifact_id"],
        "evidence_type": "reference_diagram (not a current site condition)" if category == "reference_diagram"
                         else "field_observation (visible at capture time only, not live telemetry)",
        "file_path": entry["file_path"],
        "catalogue_site_id": entry.get("site_id"),
        "catalogue_model": entry.get("equipment_model"),
        "read_method": method,
        "visible": reading,
    }
    if ocr is not None and method != "tesseract_ocr" and category != "reference_diagram":
        fields = ["model_label", "warning_code", "measured_value"]
        record["ocr_cross_check"] = {
            "ocr_text": ocr["raw_text"],
            # True/False = OCR agrees/disagrees with the vision model; None = OCR could not read that field.
            "agrees": {f: (None if not ocr.get(f) else _norm(reading.get(f)) == _norm(ocr.get(f))) for f in fields},
            "note": "OCR is a secondary check; a disagreement means the reading should be confirmed by the engineer.",
        }
    if error:
        record["vision_error"] = error
    return record
