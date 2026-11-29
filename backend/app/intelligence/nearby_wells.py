"""Nearby well search: registered wells within a radius of a point (great-circle distance).

Distance measures horizontal separation of RECORDED SURFACE coordinates only. It says nothing about
geological similarity (that is a separate concept, handled in a later stage).

Usage from the command line (backend folder):
    python -m app.intelligence.nearby_wells --lat 25.0 --lon 71.0 --radius 10
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.database.models import Document, Formation, Incident, LithologyRecord, Well, WellDocument
from app.intelligence.distance_calculator import (
    bounding_box, compass_point, haversine_km, initial_bearing_deg, validate_coordinates,
)

PROXIMITY_NOTE = (
    "Distances are great-circle (Haversine) distances between recorded surface coordinates, assuming a spherical "
    "Earth. Proximity does not imply geological similarity or similar drilling behaviour, and deviated wells may "
    "reach farther from their surface location.")
INCIDENT_NOTE = (
    "Incident counts come from the structured incident records. Incidents found only inside uploaded documents are "
    "searchable with the assistant but are not counted here, and missing records do not prove that nothing happened.")
SYNTHETIC_NOTE = "Coordinates of synthetic wells are fictional and do not represent real geographical locations."


@dataclass
class Location:
    """A proposed well location (and optionally a search radius) supplied by the user."""
    latitude: float
    longitude: float
    radius_km: Optional[float] = None


@dataclass
class NearbyWell:
    well_id: int
    well_code: str
    name: str
    field_name: Optional[str]
    latitude: float
    longitude: float
    coordinate_crs: str
    distance_km: float
    bearing_deg: float
    direction: str
    total_depth: Optional[float]
    depth_unit: str
    depth_reference: str
    status: Optional[str]
    spud_date: Optional[date]
    formations: list[str]
    lithologies: list[str]
    incident_count: int
    incident_types: dict[str, int]
    document_count: int
    indexed_document_count: int
    data_source: str
    is_synthetic: bool


@dataclass
class NearbySummary:
    wells_found: int
    nearest_km: Optional[float]
    farthest_km: Optional[float]
    total_incidents: int
    incident_counts: dict[str, int]
    formation_wells: dict[str, int]   # formation name -> number of wells that penetrated it


@dataclass
class NearbyResult:
    latitude: float
    longitude: float
    radius_km: float
    filters_applied: dict
    total_found: int
    wells: list[NearbyWell]           # at most `limit` wells, nearest first
    summary: NearbySummary            # computed over ALL wells found, not only the returned ones
    contains_synthetic_data: bool
    notes: list[str] = field(default_factory=list)


def _contains(column, text: str):
    """Case-insensitive 'contains' with wildcard characters escaped."""
    return func.lower(column).contains(text.lower(), autoescape=True)


def _document_counts(db: Session, well_ids: list[int]) -> dict[int, tuple[int, int]]:
    if not well_ids:
        return {}
    rows = db.execute(
        select(
            WellDocument.well_id,
            func.count(WellDocument.id),
            func.coalesce(func.sum(case((Document.status == "indexed", 1), else_=0)), 0),
        )
        .join(Document, Document.id == WellDocument.document_id)
        .where(WellDocument.well_id.in_(well_ids))
        .group_by(WellDocument.well_id)
    ).all()
    return {well_id: (int(total), int(indexed)) for well_id, total, indexed in rows}


def find_nearby_wells(
    db: Session, latitude: float, longitude: float, radius_km: float, *,
    incident_type: Optional[str] = None, formation: Optional[str] = None,
    lithology: Optional[str] = None, status: Optional[str] = None,
    exclude_well_id: Optional[int] = None, limit: Optional[int] = None,
) -> NearbyResult:
    validate_coordinates(latitude, longitude)
    if not (0 < radius_km <= settings.nearby_max_radius_km):
        raise ValueError(f"The radius must be greater than 0 and at most {settings.nearby_max_radius_km:g} km.")

    # Step 1: cheap rectangle in the database (uses the lat/lon index).
    lat_min, lat_max, lon_ranges = bounding_box(latitude, longitude, radius_km)
    conditions = [Well.latitude.between(lat_min, lat_max)]
    if lon_ranges is not None:
        conditions.append(or_(*[Well.longitude.between(low, high) for low, high in lon_ranges]))
    if exclude_well_id is not None:
        conditions.append(Well.id != exclude_well_id)
    if incident_type:
        conditions.append(Well.incidents.any(Incident.incident_type == incident_type))
    if formation:
        conditions.append(Well.formations.any(_contains(Formation.name, formation)))
    if lithology:
        conditions.append(Well.lithology_records.any(_contains(LithologyRecord.lithology_type, lithology)))
    if status:
        conditions.append(_contains(Well.status, status))

    candidates = db.scalars(
        select(Well).where(and_(*conditions)).options(
            selectinload(Well.formations), selectinload(Well.incidents), selectinload(Well.lithology_records))
    ).all()

    # Step 2: exact distance for the few candidates.
    measured = []
    for well in candidates:
        distance = haversine_km(latitude, longitude, well.latitude, well.longitude)
        if distance <= radius_km:
            measured.append((distance, well))
    measured.sort(key=lambda item: (item[0], item[1].well_code))

    counts = _document_counts(db, [well.id for _, well in measured])
    found: list[NearbyWell] = []
    for distance, well in measured:
        bearing = initial_bearing_deg(latitude, longitude, well.latitude, well.longitude)
        total_docs, indexed_docs = counts.get(well.id, (0, 0))
        found.append(NearbyWell(
            well_id=well.id, well_code=well.well_code, name=well.name, field_name=well.field_name,
            latitude=well.latitude, longitude=well.longitude, coordinate_crs=well.coordinate_crs,
            distance_km=round(distance, 3), bearing_deg=round(bearing, 1), direction=compass_point(bearing),
            total_depth=well.total_depth, depth_unit=well.depth_unit, depth_reference=well.depth_reference,
            status=well.status, spud_date=well.spud_date,
            formations=[f.name for f in well.formations],
            lithologies=sorted({r.lithology_type for r in well.lithology_records}),
            incident_count=len(well.incidents),
            incident_types=dict(Counter(i.incident_type for i in well.incidents)),
            document_count=total_docs, indexed_document_count=indexed_docs,
            data_source=well.data_source, is_synthetic=bool(well.is_synthetic),
        ))

    incident_counts: Counter = Counter()
    formation_wells: Counter = Counter()
    for well in found:
        incident_counts.update(well.incident_types)
        formation_wells.update(set(well.formations))
    summary = NearbySummary(
        wells_found=len(found),
        nearest_km=found[0].distance_km if found else None,
        farthest_km=found[-1].distance_km if found else None,
        total_incidents=sum(w.incident_count for w in found),
        incident_counts=dict(incident_counts),
        formation_wells=dict(formation_wells),
    )

    notes: list[str] = []
    if not found:
        notes.append(f"No registered wells lie within {radius_km:g} km of the given location.")
    else:
        notes.extend([PROXIMITY_NOTE, INCIDENT_NOTE])
        if any(w.is_synthetic for w in found):
            notes.append(SYNTHETIC_NOTE)
        other_crs = sorted({w.coordinate_crs for w in found if w.coordinate_crs.upper() != "WGS84"})
        if other_crs:
            notes.append("Some wells use another coordinate system (" + ", ".join(other_crs) + "). Their coordinates "
                         "were treated as WGS84 latitude/longitude, which may introduce positional errors.")

    filters_applied = {k: v for k, v in {
        "incident_type": incident_type, "formation": formation, "lithology": lithology, "status": status,
    }.items() if v}
    return NearbyResult(
        latitude=latitude, longitude=longitude, radius_km=radius_km, filters_applied=filters_applied,
        total_found=len(found), wells=found[:limit] if limit else found, summary=summary,
        contains_synthetic_data=any(w.is_synthetic for w in found), notes=notes,
    )


def main() -> None:
    from app.database.connection import SessionLocal

    parser = argparse.ArgumentParser(description="Find wells near a location.")
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--radius", type=float, default=settings.nearby_default_radius_km, help="radius in km")
    parser.add_argument("--incident", default=None)
    parser.add_argument("--formation", default=None)
    args = parser.parse_args()

    with SessionLocal() as db:
        result = find_nearby_wells(db, args.lat, args.lon, args.radius,
                                   incident_type=args.incident, formation=args.formation)
    print(f"\n{result.total_found} well(s) within {result.radius_km:g} km of ({result.latitude}, {result.longitude})\n")
    print(f"{'well':<9}{'km':>9}  {'dir':<4}{'status':<24}{'TD (m)':>8}{'incidents':>10}{'docs':>6}  data")
    for w in result.wells:
        td = f"{w.total_depth:.0f}" if w.total_depth is not None else "-"
        print(f"{w.well_code:<9}{w.distance_km:>9.3f}  {w.direction:<4}{(w.status or '-'):<24}{td:>8}"
              f"{w.incident_count:>10}{w.document_count:>6}  {'SYNTHETIC' if w.is_synthetic else 'real'}")
    print(f"\nIncidents recorded for these wells: {result.summary.incident_counts}")
    for note in result.notes:
        print(f"NOTE: {note}")


if __name__ == "__main__":
    main()