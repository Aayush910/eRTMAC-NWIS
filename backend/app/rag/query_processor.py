"""Understand a question: find well codes, incident types, depth ranges and the kind of question.

Rule-based on purpose: transparent, free and fast. Explicit identifiers become hard filters;
everything else only boosts ranking.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

from app.ingestion.metadata_extractor import extract_incident_types, extract_well_codes
from app.rag.keyword_index import BM25Index
from app.utils.unit_utils import to_metres

# Extra search words per incident type (domain glossary). Used for keyword search only.
INCIDENT_SYNONYMS = {
    "Lost Circulation": "lost circulation loss of returns fluid losses",
    "Stuck Pipe": "stuck pipe pipe stuck overpull jarring",
    "Differential Sticking": "differential sticking differentially stuck differential pressure",
    "Wellbore Instability": "wellbore instability borehole collapse cavings sloughing tight hole",
    "Kick": "kick influx well control pit gain shut in",
    "Mud Loss": "mud loss mud losses seepage losses lost mud",
    "Equipment Failure": "equipment failure pump failure top drive failure motor failed",
}
LITHOLOGY_WORDS = ("sandstone", "shale", "limestone", "dolomite")

NEARBY_NOTE = ("The question refers to nearby wells, but distance-based filtering is not part of this search "
               "(the Nearby Wells module is added in a later stage). All indexed wells were searched, so do "
               "not read these results as proximity-based.")

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_UNIT = r"(?:metres|meters|metre|meter|feet|foot|ft|m)(?![\w/])"
_REF = r"(?:\s*(?P<ref>MD|TVD)\b)?"
_BETWEEN_RE = re.compile(
    rf"between\s+(?P<a>{_NUM})(?:\s*{_UNIT})?\s*(?:and|to|-)\s*(?P<b>{_NUM})\s*(?P<unit>{_UNIT}){_REF}", re.I)
_RANGE_RE = re.compile(
    rf"(?<![\d.,])(?P<a>{_NUM})\s*(?:-|\u2013|to)\s*(?P<b>{_NUM})\s*(?P<unit>{_UNIT}){_REF}", re.I)
_POINT_RE = re.compile(
    rf"\b(?:at|around|near|about|approximately)\s+(?P<a>{_NUM})\s*(?P<unit>{_UNIT}){_REF}", re.I)
_RADIUS_RE = re.compile(
    rf"(?:within|inside|radius of)\s+(?P<v>{_NUM})\s*(?P<u>km|kilometres|kilometers|kilometre|kilometer|miles|mile|mi)\b", re.I)
_NEARBY_RE = re.compile(r"\b(nearby|near by|offset wells?|neighbou?ring|closest wells?|surrounding wells?|proposed well)\b", re.I)
_COMPARE_RE = re.compile(r"\b(compare|comparison|versus|vs\.?|differences?)\b", re.I)
_SUMMARY_RE = re.compile(r"\b(summary|summarise|summarize|overview|describe|what happened|tell me about)\b", re.I)
_INCIDENT_WORDS_RE = re.compile(r"\b(incidents?|problems?|issues?|troubles?|events?)\b", re.I)


@dataclass
class QueryAnalysis:
    question: str
    query_type: str = "general"   # comparison, nearby_wells, well_summary, incident_search, geology, general
    well_codes: list[str] = field(default_factory=list)
    incident_types: list[str] = field(default_factory=list)
    formation_terms: list[str] = field(default_factory=list)   # lowercase formation names or lithology words
    depth_range: Optional[tuple[float, float]] = None          # metres
    depth_reference: Optional[str] = None
    wants_nearby: bool = False
    radius_km: Optional[float] = None
    bm25_text: str = ""
    unmatched_terms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


def _parse_depth_range(text: str):
    """Returns (range in metres, MD/TVD or None, note or None)."""
    for pattern in (_BETWEEN_RE, _RANGE_RE, _POINT_RE):
        match = pattern.search(text)
        if not match:
            continue
        unit = match.group("unit").lower()
        first = to_metres(_to_float(match.group("a")), unit)
        second = to_metres(_to_float(match.group("b")), unit) if "b" in match.groupdict() and match.group("b") else first
        low, high = min(first, second), max(first, second)
        reference = match.group("ref").upper() if match.group("ref") else None
        note = None
        if unit in ("ft", "foot", "feet"):
            note = f"Depths in the question were converted from feet to metres ({low:.1f}-{high:.1f} m)."
        return (low, high), reference, note
    return None, None, None


def _parse_proximity(text: str):
    radius = None
    match = _RADIUS_RE.search(text)
    if match:
        radius = _to_float(match.group("v"))
        if match.group("u").lower().startswith("mi"):
            radius = round(radius * 1.609344, 2)
    wants_nearby = bool(_NEARBY_RE.search(text)) or radius is not None
    return wants_nearby, radius


def _formation_terms(lowered: str, index: Optional[BM25Index]) -> list[str]:
    terms: list[str] = []
    if index is not None:
        for name in index.formation_names:
            if name.lower() in lowered:
                terms.append(name.lower())
    for word in LITHOLOGY_WORDS:  # a lithology word counts only if no named formation already covers it
        if re.search(rf"\b{word}s?\b", lowered) and not any(word in term for term in terms):
            terms.append(word)
    return terms


def _classify(text: str, well_codes, incident_types, formation_terms, wants_nearby) -> str:
    if _COMPARE_RE.search(text) or len(well_codes) >= 2:
        return "comparison"
    if wants_nearby:
        return "nearby_wells"
    if len(well_codes) == 1 and _SUMMARY_RE.search(text):
        return "well_summary"
    if incident_types or _INCIDENT_WORDS_RE.search(text):
        return "incident_search"
    if formation_terms or re.search(r"\b(lithology|formation|stratigraphy)\b", text, re.I):
        return "geology"
    return "general"


def analyze_query(question: str, index: Optional[BM25Index] = None) -> QueryAnalysis:
    text = question.strip()
    lowered = text.lower()

    well_codes = extract_well_codes(text.upper())   # "nw-001" works too
    incident_types = extract_incident_types(text)
    formation_terms = _formation_terms(lowered, index)
    depth_range, reference, depth_note = _parse_depth_range(text)
    wants_nearby, radius = _parse_proximity(lowered)

    analysis = QueryAnalysis(
        question=text,
        query_type=_classify(text, well_codes, incident_types, formation_terms, wants_nearby),
        well_codes=well_codes,
        incident_types=incident_types,
        formation_terms=formation_terms,
        depth_range=depth_range,
        depth_reference=reference,
        wants_nearby=wants_nearby,
        radius_km=radius,
        bm25_text=" ".join([text] + [INCIDENT_SYNONYMS[t] for t in incident_types if t in INCIDENT_SYNONYMS]),
    )
    if depth_note:
        analysis.notes.append(depth_note)
    if wants_nearby:
        analysis.notes.append(NEARBY_NOTE)
    if index is not None:
        analysis.unmatched_terms = index.unmatched_terms(text)
        for code in well_codes:
            if code not in index.well_codes:
                analysis.notes.append(f"Well {code} does not appear in any indexed document.")
    return analysis