"""API response shapes for documents and chunks."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    file_type: str
    file_size_bytes: int
    page_count: Optional[int]
    doc_type: Optional[str]
    status: str
    error_message: Optional[str]
    chunk_count: int
    extracted_metadata: Optional[dict]
    data_source: str
    is_synthetic: bool
    created_at: datetime


class ChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    chunk_index: int
    page_number: Optional[int]
    section_label: Optional[str]
    content: str
    source_type: Optional[str]
    well_code: Optional[str]
    well_id: Optional[int]
    formation_name: Optional[str]
    depth_start: Optional[float]
    depth_end: Optional[float]
    depth_reference: Optional[str]
    incident_type: Optional[str]
    data_source: str
    is_synthetic: bool