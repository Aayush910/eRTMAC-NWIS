"""API shapes for the nearby-well endpoints."""
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from app.config import settings


class ProposedLocation(BaseModel):
    """A proposed well location, used to restrict the assistant to nearby wells."""
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    radius_km: Optional[float] = Field(default=None, gt=0, le=settings.nearby_max_radius_km)


class NearbyWellRead(BaseModel):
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


class NearbySummaryRead(BaseModel):
    wells_found: int
    nearest_km: Optional[float]
    farthest_km: Optional[float]
    total_incidents: int
    incident_counts: dict[str, int]
    formation_wells: dict[str, int]


class NearbyCenter(BaseModel):
    latitude: float
    longitude: float
    label: Optional[str] = None


class NearbyResponse(BaseModel):
    center: NearbyCenter
    radius_km: float
    filters_applied: dict
    total_found: int
    returned: int
    summary: NearbySummaryRead
    wells: list[NearbyWellRead]
    contains_synthetic_data: bool
    notes: list[str]