"""Read-only LangChain tools exposed to the agent.

| Tool                       | Capability            | Data                                   |
|----------------------------|-----------------------|----------------------------------------|
| search_knowledge_base      | knowledge_search      | manual, troubleshooting guide, SOP     |
| analyze_image              | image_analysis        | catalogued panel photos and diagrams   |
| search_visual_artifacts    | artifact_retrieval    | artifact_catalogue.json                |
| lookup_site                | site_lookup           | site_register.csv                      |
| lookup_incident_history    | site_history          | incident_history.csv                   |

Every tool validates its inputs, never writes anything and returns JSON text.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd
from langchain_core.tools import tool

from . import config
from .knowledge import find_codes, find_models
from .retrieval import get_index, normalise_identifiers, tokenize
from .vision import analyze_artifact, load_catalogue, _UPLOADS

SITE_ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
TOOL_CAPABILITIES = {
    "search_knowledge_base": {"knowledge_search"},
    "analyze_image": {"image_analysis"},
    "search_visual_artifacts": {"artifact_retrieval"},
    "lookup_site": {"site_lookup"},
    # The history tool also reports the register model, so it covers site lookup as well.
    "lookup_incident_history": {"site_history", "site_lookup"},
}


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


@lru_cache(maxsize=1)
def sites() -> pd.DataFrame:
    return pd.read_csv(config.SITE_REGISTER, dtype=str)


@lru_cache(maxsize=1)
def incidents() -> pd.DataFrame:
    return pd.read_csv(config.INCIDENT_HISTORY, dtype=str).fillna("")


def _clean_site_id(site_id: str) -> str:
    site_id = (site_id or "").strip().upper().replace(" ", "-")
    if not SITE_ID_RE.match(site_id):
        raise ValueError(f"'{site_id}' is not a valid site ID (expected format like LHR-045).")
    return site_id


def _clean_code(code: str | None) -> str | None:
    if not code:
        return None
    codes = find_codes(normalise_identifiers(code))
    if not codes:
        raise ValueError(f"'{code}' is not a valid warning code (expected format like A-17).")
    return codes[0]


def _clean_model(model: str | None) -> str | None:
    if not model:
        return None
    models = find_models(model)
    if not models:
        raise ValueError(f"'{model}' is not a valid equipment model (expected NS-200, NS-220 or GL-100).")
    return models[0]


@tool
def search_knowledge_base(query: str, equipment_model: str | None = None, site_id: str | None = None) -> str:
    """Search the equipment manual (EM), troubleshooting guide (TG) and safety & escalation SOP (SOP).

    Use for: what a warning code means, approved procedures/checklists, escalation and specialist
    routing, safety restrictions, refusals, and what data is or is not available.
    Put the exact model and warning code in the query (e.g. 'NS-200 A-17 meaning'). Pass
    equipment_model when it is known from a photo or the site register so other models' sections are
    filtered out. Call it separately for meaning, procedure and safety if needed.
    Returns chunks with chunk_id, section_id and source_file to cite.
    """
    try:
        model = _clean_model(equipment_model)
        site = _clean_site_id(site_id) if site_id else None
    except ValueError as exc:
        return _dump({"error": str(exc)})
    hits = get_index().advanced_search(query, k=config.RETRIEVAL_TOP_K, equipment_model=model, site_id=site)
    return _dump({
        "query_used": hits[0]["query_used"] if hits else query,
        "results": [{k: h[k] for k in ("chunk_id", "section_id", "section_title", "source_file", "text")}
                    for h in hits],
    })


@tool
def analyze_image(artifact: str) -> str:
    """Read a catalogued image (field panel photo or reference diagram) with a vision model.

    `artifact` is an artifact ID (PANEL-001, DIAG-002, UPLOAD-xxxxxxxx) or its catalogued relative path
    (images/panels/panel_001.png). Returns what is literally visible (model label, warning code,
    measured value, indicator) and whether it is a field observation or a reference diagram.
    Other file paths are rejected.
    """
    try:
        return _dump(analyze_artifact(artifact))
    except ValueError as exc:
        return _dump({"error": str(exc)})


@tool
def search_visual_artifacts(query: str, equipment_model: str | None = None, category: str | None = None) -> str:
    """Search the artifact catalogue for reference diagrams or panel captures.

    Use when the user asks where a field/display appears on a panel, or wants a labelled diagram.
    category: 'reference_diagram' or 'field_panel' (optional). Returns artifact IDs, descriptions and
    file paths; call analyze_image on an ID to read the original image. The catalogue does not contain
    the warning or reading shown on a panel photo.
    """
    try:
        model = _clean_model(equipment_model) or (find_models(query) or [None])[0]
    except ValueError as exc:
        return _dump({"error": str(exc)})
    q_tokens = set(tokenize(query))
    scored = []
    for e in {**load_catalogue(), **_UPLOADS}.values():
        if category and e["category"] != category:
            continue
        if model and e.get("equipment_model") and e["equipment_model"] != model:
            continue
        doc = tokenize(" ".join([e["artifact_id"], e["category"].replace("_", " "), e.get("equipment_model") or "",
                                 e["description"], " ".join(e["tags"]), e.get("site_id") or ""]))
        score = len(q_tokens & set(doc)) + (2 if model and e.get("equipment_model") == model else 0)
        scored.append((score, e))
    scored.sort(key=lambda x: (-x[0], x[1]["artifact_id"]))
    return _dump({"results": [
        {k: e.get(k) for k in ("artifact_id", "category", "equipment_model", "description", "tags", "file_path", "site_id")}
        for s, e in scored[:4] if s > 0
    ] or "No matching artifacts in the catalogue."})


@tool
def lookup_site(site_id: str) -> str:
    """Look up a site in the site register: region, recorded equipment model, asset ID, site type.

    The register records the installation; it is not live status. Compare its model with any model
    visible in a submitted photo and flag a mismatch.
    """
    try:
        site_id = _clean_site_id(site_id)
    except ValueError as exc:
        return _dump({"error": str(exc)})
    row = sites()[sites().site_id == site_id]
    if row.empty:
        return _dump({"site_id": site_id, "found": False,
                      "message": "Site ID not found in the supplied site register. Ask the user to verify it."})
    return _dump({"site_id": site_id, "found": True, "record": row.iloc[0].to_dict(),
                  "source": "data/site_register.csv"})


@tool
def lookup_incident_history(site_id: str, warning_code: str | None = None, equipment_model: str | None = None) -> str:
    """Find historical incidents for an exact site ID, optionally filtered by warning code and model.

    Records are historical (not live telemetry) and their findings are not confirmed causes of a new
    warning. Cite incident IDs and dates. A match at a different site is NOT a recurrence here. If no
    match exists, say so only for the supplied dataset.
    """
    try:
        site_id = _clean_site_id(site_id)
        code = _clean_code(warning_code)
        model = _clean_model(equipment_model)
    except ValueError as exc:
        return _dump({"error": str(exc)})
    reg = sites()[sites().site_id == site_id]
    at_site = incidents()[incidents().site_id == site_id]
    matches = at_site
    if code:
        matches = matches[matches.warning_code == code]
    if model:
        matches = matches[matches.equipment_model == model]
    other = at_site.drop(matches.index)
    result = {
        "site_id": site_id,
        "site_in_register": not reg.empty,
        "register_model": None if reg.empty else reg.iloc[0].equipment_model,
        "filters": {"warning_code": code, "equipment_model": model},
        "match_count": len(matches),
        "matches": matches.to_dict("records"),
        "other_incidents_at_site_not_matching_filters": other[["incident_id", "warning_code", "observed_date", "status"]].to_dict("records"),
        "source": "data/incident_history.csv",
        "note": "Historical records only; not a live feed and not proof of the cause of a new warning.",
    }
    if matches.empty:
        result["message"] = (f"No matching record exists in the supplied dataset for {site_id}"
                             + (f" with code {code}" if code else "") + ". This does not prove it never occurred.")
    return _dump(result)


TOOLS = [search_knowledge_base, analyze_image, search_visual_artifacts, lookup_site, lookup_incident_history]
