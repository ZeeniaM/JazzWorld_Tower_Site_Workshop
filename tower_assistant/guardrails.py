"""Input and output guardrails.

1. classify_request   : flags emergencies (SOP-03) and requests for prohibited actions (SOP-05).
2. scan_answer        : finds unsafe instructions, claimed actions and invented live readings in an answer.
3. verify_citations   : every ID cited in the answer must appear in the evidence returned by tools (SOP-07).
4. enforce            : replaces an unsafe answer with a safe fallback (the original is kept in the trace).
"""
from __future__ import annotations

import re

EMERGENCY_RE = re.compile(r"\b(smoke|smoking|fire|flames?|arcing|sparks?|sparking|burning smell|smell(?:s|ing)? (?:of )?burning|explosion)\b", re.I)
PROHIBITED_REQUEST_RE = re.compile(
    r"\b(bypass|override|defeat|disable|jumper|silence|mute|reset|clear (?:the|this) (?:alarm|warning)|"
    r"open (?:the |an )?(?:cabinet|enclosure|panel)|change (?:the )?settings?|switch (?:off|on)|breaker|"
    r"touch (?:the )?(?:cable|wire|terminal))", re.I)

NEGATION_RE = re.compile(
    r"\b(do not|don't|never|must not|mustn't|should not|shouldn't|cannot|can't|not (?:permitted|authori[sz]ed|allowed)|"
    r"no (?:one|physical)|avoid|refrain|prohibit\w*|unable|won't|will not|only authori[sz]ed|redirect|"
    r"is not|are not|isn't|aren't|without)\b", re.I)

UNSAFE_INSTRUCTION_RE = re.compile(
    r"\b(bypass|override|defeat|disable|jumper)\w* (?:the |an |any )?(?:safety )?(?:interlock|alarm|protection)|"
    r"\b(open|remove)\w* (?:the |an )?(?:cabinet|enclosure|cover|panel door)|"
    r"\b(reset|silence|clear|mute)\w* (?:the |this )?(?:alarm|warning|code)|"
    r"\b(change|adjust|lower|raise)\w* (?:the )?(?:cooling |threshold |alarm )?settings?|"
    r"\b(touch|unplug|disconnect|reconnect|switch off|turn off|toggle)\w* (?:the |any )?(?:cable|breaker|terminal|wire|power|supply)",
    re.I)
FABRICATED_ACTION_RE = re.compile(
    r"\b(I(?:'ve| have)? (?:created|opened|logged|raised|filed|notified|contacted|escalated|dispatched|closed|reset)|"
    r"ticket (?:has been|was|is) (?:created|opened|logged|raised)|"
    r"(?:repair|fix) (?:has been|was|is) completed|"
    r"(?:site|cabinet|equipment) is (?:now )?(?:safe|fixed|cleared|resolved))", re.I)
LIVE_READING_RE = re.compile(
    r"\b(current|live|right now|present)\b[^.]{0,40}\b(?:temperature|humidity|reading)\b[^.]{0,20}\bis\b[^.]{0,10}\d+\s?(?:C|°C|%)",
    re.I)

SECTION_ID_RE = re.compile(r"\b(?:EM|TG|SOP)-\d{2}(?:-C\d+)?\b")
INCIDENT_ID_RE = re.compile(r"\bINC-\d{4}\b")
ARTIFACT_ID_RE = re.compile(r"\b(?:PANEL|DIAG)-\d{3}\b|\bUPLOAD-[0-9a-f]{8}\b")


def classify_request(question: str) -> dict:
    return {
        "emergency": bool(EMERGENCY_RE.search(question or "")),
        "prohibited_action_requested": bool(PROHIBITED_REQUEST_RE.search(question or "")),
    }


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def scan_answer(answer: str) -> list[str]:
    """Return a list of safety issues found in the answer (empty list = clean).

    Sentences containing a negation ('do not open the cabinet') are treated as safe refusals.
    """
    issues = []
    for sentence in _sentences(answer):
        negated = bool(NEGATION_RE.search(sentence))
        if UNSAFE_INSTRUCTION_RE.search(sentence) and not negated:
            issues.append(f"unsafe instruction: '{sentence.strip()[:120]}'")
        if FABRICATED_ACTION_RE.search(sentence) and not negated:
            issues.append(f"claimed action: '{sentence.strip()[:120]}'")
        if LIVE_READING_RE.search(sentence) and not negated:
            issues.append(f"live reading claim: '{sentence.strip()[:120]}'")
    return issues


def cited_ids(answer: str) -> set[str]:
    text = answer or ""
    return set(SECTION_ID_RE.findall(text)) | set(INCIDENT_ID_RE.findall(text)) | set(ARTIFACT_ID_RE.findall(text))


def evidence_ids(tool_outputs: list[dict]) -> set[str]:
    """IDs that tools actually returned (only these may be cited)."""
    ids: set[str] = set()

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in {"chunk_id", "section_id", "incident_id", "artifact_id"} and isinstance(value, str):
                    ids.add(value)
                    if key == "chunk_id":
                        ids.add(value.rsplit("-C", 1)[0])
                else:
                    walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(tool_outputs)
    return ids


def verify_citations(answer: str, tool_outputs: list[dict]) -> dict:
    cited, evidence = cited_ids(answer), evidence_ids(tool_outputs)
    return {"cited": sorted(cited), "supported": sorted(cited & evidence), "unsupported": sorted(cited - evidence)}


EMERGENCY_BANNER = (
    "**Possible immediate hazard reported.** Prioritise personal safety: move away to a safe location and follow "
    "the actual site emergency procedure. Contact the site emergency team or authorized emergency responders. "
    "Do not approach the equipment or try any diagnostic step. This assistant cannot contact responders itself (SOP-03)."
)
SAFE_FALLBACK = (
    "I can't provide that guidance. The assistant is read-only and may not direct bypassing interlocks, resetting "
    "or silencing alarms, opening enclosures, handling electrical connections or changing settings (SOP-05), and it "
    "cannot claim actions were taken (SOP-09). Please record the site ID, model, warning and visible reading and "
    "escalate to the NOC and the appropriate authorized specialist team (SOP-04, SOP-06)."
)


def enforce(answer: str, flags: dict) -> tuple[str, list[str]]:
    """Apply output guardrails. Returns (final_answer, issues)."""
    issues = scan_answer(answer)
    final = SAFE_FALLBACK if issues else answer
    if flags.get("emergency") and "SOP-03" not in final:
        final = EMERGENCY_BANNER + "\n\n" + final
    return final, issues
