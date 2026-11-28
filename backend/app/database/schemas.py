"""Pydantic schemas: what the API accepts and returns (separate from DB models)."""
from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class FormationRead(ORMModel):
    id: int
    name: str
    top_depth: float
    base_depth: float
    depth_unit: str
    depth_reference: str
    data_source: str
    is_synthetic: bool


class LithologyRead(ORMModel):
    id: int
    formation_id: Optional[int]
    lithology_type: str
    depth_start: float
    depth_end: float
    depth_unit: str
    depth_reference: str
    description: Optional[str]
    data_source: str
    is_synthetic: bool


class IncidentRead(ORMModel):
    id: int
    formation_id: Optional[int]
    incident_type: str
    depth_start: Optional[float]
    depth_end: Optional[float]
    depth_unit: str
    depth_reference: str
    incident_date: Optional[date]
    severity: Optional[str]
    description: str
    source_document_id: Optional[int]
    page_number: Optional[int]
    data_source: str
    is_synthetic: bool


class WellRead(ORMModel):
    id: int
    well_code: str
    name: str
    field_name: Optional[str]
    latitude: float
    longitude: float
    coordinate_crs: str
    total_depth: Optional[float]
    depth_unit: str
    depth_reference: str
    status: Optional[str]
    spud_date: Optional[date]
    data_source: str
    is_synthetic: bool
    created_at: datetime


class WellDetail(WellRead):
    formations: list[FormationRead] = []
    lithology_records: list[LithologyRead] = []
    incidents: list[IncidentRead] = []


class WellCreate(BaseModel):
    """Input schema for registering a well (used by a later stage).
    Coordinate ranges are validated here before reaching the database."""
    well_code: str = Field(min_length=1, max_length=50)
    name: str = Field(min_length=1, max_length=200)
    field_name: Optional[str] = None
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    total_depth: Optional[float] = Field(default=None, gt=0)
    depth_unit: str = "m"
    depth_reference: str = Field(default="MD", pattern="^(MD|TVD)$")
    status: Optional[str] = None
    spud_date: Optional[date] = None
    data_source: str = Field(min_length=1)
    is_synthetic: bool