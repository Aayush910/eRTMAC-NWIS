"""The whole search side of RAG in one call (no LLM): analyse, locate, plan, retrieve, gate.
Used by the chat service and by the evaluation, so both measure the same thing."""
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.intelligence import nearby_wells
from app.intelligence.nearby_wells import Location
from app.rag import evidence_gate, keyword_index
from app.rag.decomposition import Plan, build_plan, run_plan
from app.rag.evidence_gate import GateDecision
from app.rag.hybrid_search import SearchFilters
from app.rag.query_processor import QueryAnalysis, analyze_query
from app.rag.retriever import RetrievedChunk

MAX_NEARBY_WELLS = 200
MAX_LISTED_WELLS = 15
NO_LOCATION_NOTE = (
    "The question refers to nearby wells, but no proposed well location (latitude and longitude) was supplied, so no "
    "distance filtering was applied. All indexed wells were searched; do not read these results as proximity-based.")


@dataclass
class SearchOutcome:
    analysis: QueryAnalysis
    filters: SearchFilters
    plan: Plan
    retrieved: list[RetrievedChunk]
    notes: list[str]
    gate: GateDecision
    nearby: Optional[dict] = None   # set when a proposed location was used


@dataclass
class _LocationResult:
    well_codes: list[str]
    info: dict
    steps: list[str]
    notes: list[str]
    empty_detail: Optional[str]     # set when no well qualifies: the search must NOT fall back to all wells


def _apply_location(db: Session, location: Location, analysis: QueryAnalysis, explicit_codes: list[str]) -> _LocationResult:
    radius = location.radius_km or analysis.radius_km or settings.nearby_default_radius_km
    notes: list[str] = []
    if location.radius_km and analysis.radius_km and abs(location.radius_km - analysis.radius_km) > 1e-9:
        notes.append(f"The radius in the request ({location.radius_km:g} km) was used instead of the one in the "
                     f"question ({analysis.radius_km:g} km).")

    result = nearby_wells.find_nearby_wells(
        db, location.latitude, location.longitude, radius, limit=MAX_NEARBY_WELLS)
    near_codes = [w.well_code for w in result.wells]
    if result.total_found > len(near_codes):
        notes.append(f"{result.total_found} wells lie within the radius; only the nearest {len(near_codes)} were searched.")

    well_codes = near_codes
    if explicit_codes:   # wells named in the question must ALSO be inside the radius
        well_codes = [code for code in explicit_codes if code in near_codes]
        outside = [code for code in explicit_codes if code not in near_codes]
        if outside:
            notes.append(f"{', '.join(outside)} named in the question lie outside the {radius:g} km radius "
                         "and were excluded.")

    steps = [f"Find registered wells within {radius:g} km of ({location.latitude:.5f}, {location.longitude:.5f}) "
             f"using Haversine distance on their recorded coordinates: {result.total_found} found."]
    if result.wells:
        listing = ", ".join(f"{w.well_code} ({w.distance_km:.1f} km)" for w in result.wells[:MAX_LISTED_WELLS])
        extra = f" and {len(result.wells) - MAX_LISTED_WELLS} more" if len(result.wells) > MAX_LISTED_WELLS else ""
        notes.append(f"Wells within {radius:g} km of the proposed location, with distances calculated by the system "
                     f"from recorded coordinates: {listing}{extra}.")

    empty_detail = None
    if not well_codes:
        if explicit_codes and near_codes:
            empty_detail = (f"The well(s) named in the question ({', '.join(explicit_codes)}) lie outside the "
                            f"{radius:g} km search radius.")
        else:
            empty_detail = (f"No registered wells lie within {radius:g} km of the proposed location "
                            f"({location.latitude:.5f}, {location.longitude:.5f}).")

    info = {
        "latitude": location.latitude, "longitude": location.longitude, "radius_km": radius,
        "wells_found": result.total_found, "wells_searched": len(well_codes),
        "distances_km": {w.well_code: w.distance_km for w in result.wells},
    }
    return _LocationResult(well_codes, info, steps, notes, empty_detail)


def run_search(
    db: Session, question: str, *, top_k: Optional[int] = None, well_code: Optional[str] = None,
    incident_type: Optional[str] = None, document_ids: Optional[list[int]] = None,
    mode: Optional[str] = None, rerank: Optional[bool] = None, location: Optional[Location] = None,
) -> SearchOutcome:
    top_k = top_k or settings.rag_top_k
    analysis = analyze_query(question, keyword_index.get_index(db))
    explicit_codes = [well_code] if well_code else list(analysis.well_codes)   # an explicit API choice wins
    notes = list(analysis.notes)
    if analysis.unmatched_terms:
        notes.append("These words from the question appear in none of the indexed documents: "
                     + ", ".join(analysis.unmatched_terms) + ".")

    well_codes = explicit_codes
    nearby_info: Optional[dict] = None
    nearby_steps: list[str] = []
    empty_detail: Optional[str] = None
    if location is not None:
        located = _apply_location(db, location, analysis, explicit_codes)
        well_codes, nearby_info, nearby_steps, empty_detail = located.well_codes, located.info, located.steps, located.empty_detail
        notes.extend(located.notes)
    elif analysis.wants_nearby:
        notes.append(NO_LOCATION_NOTE)

    filters = SearchFilters(
        well_codes=well_codes,
        incident_type=incident_type,
        document_ids=list(document_ids or []),
        depth_range=analysis.depth_range,
        prefer_incident_types=list(analysis.incident_types),
        prefer_formation_terms=list(analysis.formation_terms),
    )

    if empty_detail:
        # An EMPTY well list would mean "no filter", so searching must stop here instead of using all wells.
        plan = Plan(steps=nearby_steps + ["No registered well qualifies, so nothing was searched."])
        gate = GateDecision(True, "no_nearby_wells", empty_detail)
        return SearchOutcome(analysis, filters, plan, [], notes, gate, nearby_info)

    plan = build_plan(analysis, filters, top_k, mode)
    plan.steps = nearby_steps + plan.steps
    retrieved, plan_notes = run_plan(db, plan, question, analysis.bm25_text, mode=mode, rerank=rerank)
    notes.extend(plan_notes)

    gate = evidence_gate.decide(question, retrieved)
    notes.extend(gate.notes)
    return SearchOutcome(analysis, filters, plan, retrieved, notes, gate, nearby_info)