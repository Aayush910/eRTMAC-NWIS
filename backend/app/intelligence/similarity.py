"""Well comparison and geological similarity.

Geological similarity score (0 to 1), documented so it can be explained in a viva:

    score = 0.50 * formation_overlap + 0.30 * lithology_overlap + 0.20 * depth_ratio

    formation_overlap  Jaccard index of the formation names:  |A and B| / |A or B|
    lithology_overlap  Jaccard index of the lithology types
    depth_ratio        min(TD_a, TD_b) / max(TD_a, TD_b), after converting both depths to metres

If a component cannot be computed (a well has no formations recorded, no depth, ...), it is left out and the
remaining weights are rescaled to add up to 1. `data_coverage` reports the share of the weight that was available,
so a score built from one component is visibly less reliable than one built from three.

Separate from the score, and NEVER blended into it:
    behaviour_similarity   cosine similarity of the two wells' incident-type counts (drilling experience)
    distance_km            Haversine distance between surface locations (proximity, Stage 7)

Similarity compares RECORDED structured data only. It does not prove that two wells behave alike, and
the weights are a documented design choice, not a calibrated model.
"""
import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

from app.intelligence.distance_calculator import haversine_km

WEIGHTS = {"formations": 0.50, "lithology": 0.30, "depth": 0.20}
MIN_COMPARE, MAX_COMPARE = 2, 5
METRES_PER_UNIT = {"m": 1.0, "meter": 1.0, "metre": 1.0, "meters": 1.0, "metres": 1.0,
                   "ft": 0.3048, "feet": 0.3048, "foot": 0.3048}

METHOD_NOTE = (
    "Geological similarity = 0.50 x formation overlap + 0.30 x lithology overlap + 0.20 x total-depth ratio "
    "(overlaps are Jaccard indexes). Components with missing data are left out and the other weights rescaled; "
    "data_coverage shows how much of the score was available. The weights are a documented design choice, "
    "not a calibrated model.")
SEPARATION_NOTE = (
    "Similarity uses recorded formations, lithologies and total depth only. Incident history (behaviour_similarity) "
    "and distance are reported separately and are not part of the geological score. Similar wells may still behave "
    "differently, and distant wells may be geologically similar.")
SYNTHETIC_NOTE = "Some wells are synthetic; their formations, depths and coordinates are fictional."


class WellNotFoundError(LookupError):
    """A requested well id does not exist."""


@dataclass
class WellProfile:
    well_id: int
    well_code: str
    name: str
    latitude: float
    longitude: float
    total_depth: Optional[float]
    depth_unit: str
    formations: dict[str, str] = field(default_factory=dict)    # normalised name -> display name
    lithologies: dict[str, str] = field(default_factory=dict)
    incident_counts: dict[str, int] = field(default_factory=dict)
    is_synthetic: bool = False

    @property
    def depth_m(self) -> Optional[float]:
        factor = METRES_PER_UNIT.get((self.depth_unit or "").strip().lower())
        if factor is None or self.total_depth is None or self.total_depth <= 0:
            return None
        return self.total_depth * factor


def _norm(name: str) -> str:
    return " ".join(name.lower().split())


def _name_map(names) -> dict[str, str]:
    return {_norm(n): n.strip() for n in names if n and n.strip()}


# ---------------------------------------------------------------- scoring (pure functions)
def jaccard(a: set, b: set) -> Optional[float]:
    """None when either side is empty: missing data is unknown, not 'different'."""
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def depth_ratio(a: WellProfile, b: WellProfile) -> Optional[float]:
    da, db = a.depth_m, b.depth_m
    if da is None or db is None:
        return None
    return min(da, db) / max(da, db)


def cosine(a: dict[str, int], b: dict[str, int]) -> Optional[float]:
    if not a or not b:
        return None
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else None


def geological_similarity(a: WellProfile, b: WellProfile) -> dict:
    values = {
        "formations": jaccard(set(a.formations), set(b.formations)),
        "lithology": jaccard(set(a.lithologies), set(b.lithologies)),
        "depth": depth_ratio(a, b),
    }
    available = {k: v for k, v in values.items() if v is not None}
    coverage = sum(WEIGHTS[k] for k in available)
    score = sum(WEIGHTS[k] * v for k, v in available.items()) / coverage if coverage else None
    return {
        "score": None if score is None else round(score, 4),
        "data_coverage": round(coverage, 2),
        "components": {k: {"value": None if v is None else round(v, 4), "weight": WEIGHTS[k], "used": v is not None}
                       for k, v in values.items()},
    }


def pair_comparison(a: WellProfile, b: WellProfile) -> dict:
    behaviour = cosine(a.incident_counts, b.incident_counts)
    shared_types = sorted(set(a.incident_counts) & set(b.incident_counts))
    return {
        "well_a": a.well_code, "well_b": b.well_code,
        "geological_similarity": geological_similarity(a, b),
        "behaviour_similarity": None if behaviour is None else round(behaviour, 4),
        "distance_km": round(haversine_km(a.latitude, a.longitude, b.latitude, b.longitude), 3),
        "shared_formations": sorted(a.formations[k] for k in a.formations.keys() & b.formations.keys()),
        "only_in_a_formations": sorted(a.formations[k] for k in a.formations.keys() - b.formations.keys()),
        "only_in_b_formations": sorted(b.formations[k] for k in b.formations.keys() - a.formations.keys()),
        "shared_lithologies": sorted(a.lithologies[k] for k in a.lithologies.keys() & b.lithologies.keys()),
        "shared_incident_types": shared_types,
    }


def _profile_summary(p: WellProfile) -> dict:
    return {
        "well_id": p.well_id, "well_code": p.well_code, "name": p.name,
        "latitude": p.latitude, "longitude": p.longitude,
        "total_depth": p.total_depth, "depth_unit": p.depth_unit,
        "formations": sorted(p.formations.values()), "lithologies": sorted(p.lithologies.values()),
        "incident_counts": dict(sorted(p.incident_counts.items())), "is_synthetic": p.is_synthetic,
    }


def compare_profiles(profiles: list[WellProfile]) -> dict:
    if not MIN_COMPARE <= len(profiles) <= MAX_COMPARE:
        raise ValueError(f"Compare between {MIN_COMPARE} and {MAX_COMPARE} wells.")
    formation_matrix: dict[str, list[str]] = {}
    for p in profiles:
        for key, display in p.formations.items():
            formation_matrix.setdefault(display, []).append(p.well_code)
    incident_matrix: dict[str, dict[str, int]] = {}
    for p in profiles:
        for incident_type, count in p.incident_counts.items():
            incident_matrix.setdefault(incident_type, {})[p.well_code] = count

    notes = [METHOD_NOTE, SEPARATION_NOTE]
    if any(p.is_synthetic for p in profiles):
        notes.append(SYNTHETIC_NOTE)
    thin = [p.well_code for p in profiles if not p.formations and not p.lithologies]
    if thin:
        notes.append("No formation or lithology data is recorded for: " + ", ".join(thin) + ".")
    return {
        "wells": [_profile_summary(p) for p in profiles],
        "pairs": [pair_comparison(a, b) for a, b in combinations(profiles, 2)],
        "formation_matrix": dict(sorted(formation_matrix.items())),
        "incident_matrix": dict(sorted(incident_matrix.items())),
        "contains_synthetic_data": any(p.is_synthetic for p in profiles),
        "notes": notes,
    }


def rank_profiles(target: WellProfile, others: list[WellProfile], *, limit: int = 10, min_score: float = 0.0,
                  radius_km: Optional[float] = None) -> dict:
    rows = []
    for other in others:
        pair = pair_comparison(target, other)
        score = pair["geological_similarity"]["score"]
        if score is None or score < min_score:
            continue
        if radius_km is not None and pair["distance_km"] > radius_km:
            continue
        rows.append({"well_id": other.well_id, "well_code": other.well_code, "name": other.name,
                     "similarity": score, "data_coverage": pair["geological_similarity"]["data_coverage"],
                     "components": pair["geological_similarity"]["components"],
                     "behaviour_similarity": pair["behaviour_similarity"], "distance_km": pair["distance_km"],
                     "shared_formations": pair["shared_formations"], "shared_lithologies": pair["shared_lithologies"],
                     "is_synthetic": other.is_synthetic})
    rows.sort(key=lambda r: (-r["similarity"], r["distance_km"], r["well_code"]))
    notes = [METHOD_NOTE, SEPARATION_NOTE]
    if target.is_synthetic or any(r["is_synthetic"] for r in rows):
        notes.append(SYNTHETIC_NOTE)
    if not rows:
        notes.append("No other well has a computable similarity score under these filters.")
    return {"target": _profile_summary(target), "total_matches": len(rows), "returned": min(limit, len(rows)),
            "min_score": min_score, "radius_km": radius_km, "similar_wells": rows[:limit], "notes": notes}


# ---------------------------------------------------------------- database layer
def _to_profile(well) -> WellProfile:
    counts: dict[str, int] = {}
    for incident in well.incidents:
        counts[incident.incident_type] = counts.get(incident.incident_type, 0) + 1
    return WellProfile(
        well_id=well.id, well_code=well.well_code, name=well.name, latitude=well.latitude, longitude=well.longitude,
        total_depth=well.total_depth, depth_unit=well.depth_unit,
        formations=_name_map(f.name for f in well.formations),
        lithologies=_name_map(r.lithology_type for r in well.lithology_records),
        incident_counts=counts, is_synthetic=bool(well.is_synthetic))


def load_profiles(db, well_ids: Optional[list[int]] = None, *, exclude_id: Optional[int] = None) -> list[WellProfile]:
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from app.database.models import Well

    stmt = select(Well).options(selectinload(Well.formations), selectinload(Well.incidents),
                                selectinload(Well.lithology_records)).order_by(Well.well_code)
    if well_ids is not None:
        stmt = stmt.where(Well.id.in_(well_ids))
    if exclude_id is not None:
        stmt = stmt.where(Well.id != exclude_id)
    return [_to_profile(w) for w in db.scalars(stmt)]


def compare_wells(db, well_ids: list[int]) -> dict:
    ids = list(dict.fromkeys(well_ids))   # drop repeats, keep the order the user gave
    if not MIN_COMPARE <= len(ids) <= MAX_COMPARE:
        raise ValueError(f"Compare between {MIN_COMPARE} and {MAX_COMPARE} different wells.")
    found = {p.well_id: p for p in load_profiles(db, ids)}
    missing = [i for i in ids if i not in found]
    if missing:
        raise WellNotFoundError(f"Well id(s) not found: {missing}")
    return compare_profiles([found[i] for i in ids])


def similar_wells(db, well_id: int, *, limit: int = 10, min_score: float = 0.0,
                  radius_km: Optional[float] = None) -> dict:
    targets = load_profiles(db, [well_id])
    if not targets:
        raise WellNotFoundError(f"Well id {well_id} not found.")
    return rank_profiles(targets[0], load_profiles(db, exclude_id=well_id), limit=limit, min_score=min_score,
                         radius_km=radius_km)


# ---------------------------------------------------------------- command line
def main() -> None:
    import argparse

    from app.database.connection import SessionLocal

    parser = argparse.ArgumentParser(description="Compare wells or find geologically similar wells.")
    parser.add_argument("--similar-to", type=int, help="well id: rank the other wells by similarity")
    parser.add_argument("--compare", type=int, nargs="+", help="2-5 well ids to compare")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    with SessionLocal() as db:
        if args.similar_to:
            result = similar_wells(db, args.similar_to, limit=args.limit)
            print(f"\nWells most similar to {result['target']['well_code']}:\n")
            print(f"{'well':<9}{'score':>7}{'cover':>7}{'behav':>7}{'km':>9}  shared formations")
            for r in result["similar_wells"]:
                behaviour = "-" if r["behaviour_similarity"] is None else f"{r['behaviour_similarity']:.2f}"
                print(f"{r['well_code']:<9}{r['similarity']:>7.3f}{r['data_coverage']:>7.2f}{behaviour:>7}"
                      f"{r['distance_km']:>9.2f}  {', '.join(r['shared_formations']) or '-'}")
        elif args.compare:
            result = compare_wells(db, args.compare)
            for pair in result["pairs"]:
                g = pair["geological_similarity"]
                print(f"{pair['well_a']} vs {pair['well_b']}: score {g['score']} (coverage {g['data_coverage']}), "
                      f"behaviour {pair['behaviour_similarity']}, {pair['distance_km']} km, "
                      f"shared formations {pair['shared_formations']}")
        else:
            parser.error("give --similar-to or --compare")
        for note in result["notes"]:
            print(f"NOTE: {note}")


if __name__ == "__main__":
    main()
