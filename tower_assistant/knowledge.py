"""Load the three reference files and split them into section-aware chunks.

Every chunk keeps: chunk_id (unique), section_id (EM/TG/SOP), section_title, source_file, doc_type,
revision, and the equipment models / warning codes it mentions (used for filtering).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config

SECTION_HEADER = re.compile(r"^((?:EM|TG|SOP)-\d{2})\s*\|\s*(.+?)\s*$")
REVISION = re.compile(r"Revision\s+([\d.]+)\s*\|\s*(\d{4}-\d{2}-\d{2})")
MODEL_RE = re.compile(r"\b(NS|GL)[\s-]?(\d{3})\b", re.I)
CODE_RE = re.compile(r"\b([AHP])[\s-]?(\d{2})\b")
DOC_TYPES = {
    "equipment_manual.txt": "equipment_manual",
    "troubleshooting_guide.txt": "troubleshooting_guide",
    "safety_escalation_sop.txt": "safety_sop",
}


def find_models(text: str) -> list[str]:
    """Normalise model mentions: 'ns200', 'NS 200' -> 'NS-200'."""
    return sorted({f"{a.upper()}-{b}" for a, b in MODEL_RE.findall(text)})


def find_codes(text: str) -> list[str]:
    """Normalise warning-code mentions: 'A17', 'A 17' -> 'A-17' (upper-case letters only)."""
    return sorted({f"{a}-{b}" for a, b in CODE_RE.findall(text)})


@dataclass
class Chunk:
    chunk_id: str
    text: str                       # header + body, this is what gets embedded / indexed
    section_id: str
    section_title: str
    source_file: str
    doc_type: str
    revision: str
    models: list[str] = field(default_factory=list)       # models mentioned anywhere in the section
    codes: list[str] = field(default_factory=list)        # codes mentioned anywhere in the section
    title_models: list[str] = field(default_factory=list)  # models the section is *about* (from its title)
    title_codes: list[str] = field(default_factory=list)   # codes the section is *about*

    @property
    def metadata(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "text"}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def parse_sections(path) -> tuple[str, list[dict]]:
    """Return (revision, [{section_id, title, body}]) for one reference file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    revision_match = REVISION.search("\n".join(lines[:5]))
    revision = f"{revision_match.group(1)} ({revision_match.group(2)})" if revision_match else "unknown"
    sections, current = [], None
    for line in lines:
        header = SECTION_HEADER.match(line)
        if header:
            current = {"section_id": header.group(1), "title": header.group(2), "body": []}
            sections.append(current)
        elif current is not None and line.strip():
            current["body"].append(line.strip())
    for s in sections:
        s["body"] = " ".join(s["body"])
    return revision, sections


def load_chunks(window: int = 3, stride: int = 2) -> list[Chunk]:
    """Sentence-window chunking inside each section (3 sentences, 1 sentence overlap).

    Sections are never mixed, so every chunk maps to exactly one ground-truth section. The section
    header is prepended to each chunk so that a chunk is still self-explanatory on its own.
    """
    chunks: list[Chunk] = []
    for name in config.KB_FILES:
        path = config.KB_DIR / name
        revision, sections = parse_sections(path)
        for s in sections:
            sentences = split_sentences(s["body"])
            starts = list(range(0, max(len(sentences) - window, 0) + 1, stride))
            if starts[-1] + window < len(sentences):
                starts.append(len(sentences) - window)
            full_text = f"{s['title']} {s['body']}"
            for n, start in enumerate(starts, 1):
                body = " ".join(sentences[start:start + window])
                chunks.append(Chunk(
                    chunk_id=f"{s['section_id']}-C{n}",
                    text=f"[{s['section_id']} | {s['title']}]\n{body}",
                    section_id=s["section_id"],
                    section_title=s["title"],
                    source_file=f"knowledge_base/{name}",
                    doc_type=DOC_TYPES[name],
                    revision=revision,
                    models=find_models(full_text),
                    codes=find_codes(full_text),
                    title_models=find_models(s["title"]),
                    title_codes=find_codes(s["title"]),
                ))
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk IDs must be unique"
    return chunks
