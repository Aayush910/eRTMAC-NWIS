"""SQLAlchemy models: one class per table."""
from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import (
    JSON, Boolean, CheckConstraint, Date, DateTime, Float, ForeignKey,
    Index, Integer, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.database.constants import (
    DEPTH_REFERENCES, DOCUMENT_STATUSES, INCIDENT_TYPES, USER_ROLES,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _in(column: str, values: list[str]) -> str:
    """Build a SQL fragment like: depth_reference IN ('MD', 'TVD')."""
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class ProvenanceMixin:
    """Required on every data table: where did this record come from?
    No default on purpose, so code must state it explicitly."""
    data_source: Mapped[str] = mapped_column(String(255))
    is_synthetic: Mapped[bool] = mapped_column(Boolean)


class User(Base, TimestampMixin):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint(_in("role", USER_ROLES), name="ck_users_role"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255))  # never plain text
    role: Mapped[str] = mapped_column(String(20), default="engineer")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Well(Base, TimestampMixin, ProvenanceMixin):
    __tablename__ = "wells"
    __table_args__ = (
        CheckConstraint("latitude BETWEEN -90 AND 90", name="ck_wells_latitude"),
        CheckConstraint("longitude BETWEEN -180 AND 180", name="ck_wells_longitude"),
        CheckConstraint(_in("depth_reference", DEPTH_REFERENCES), name="ck_wells_depth_reference"),
        Index("ix_wells_lat_lon", "latitude", "longitude"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    well_code: Mapped[str] = mapped_column(String(50), unique=True, index=True)  # e.g. NW-001
    name: Mapped[str] = mapped_column(String(200))
    field_name: Mapped[Optional[str]] = mapped_column(String(200))
    latitude: Mapped[float] = mapped_column(Float)    # decimal degrees
    longitude: Mapped[float] = mapped_column(Float)   # decimal degrees
    coordinate_crs: Mapped[str] = mapped_column(String(20), default="WGS84")
    total_depth: Mapped[Optional[float]] = mapped_column(Float)
    depth_unit: Mapped[str] = mapped_column(String(10), default="m")
    depth_reference: Mapped[str] = mapped_column(String(10), default="MD")
    status: Mapped[Optional[str]] = mapped_column(String(50))
    spud_date: Mapped[Optional[date]] = mapped_column(Date)

    formations: Mapped[list["Formation"]] = relationship(
        back_populates="well", cascade="all, delete-orphan", order_by="Formation.top_depth")
    lithology_records: Mapped[list["LithologyRecord"]] = relationship(
        back_populates="well", cascade="all, delete-orphan", order_by="LithologyRecord.depth_start")
    incidents: Mapped[list["Incident"]] = relationship(
        back_populates="well", cascade="all, delete-orphan", order_by="Incident.depth_start")
    well_documents: Mapped[list["WellDocument"]] = relationship(
        back_populates="well", cascade="all, delete-orphan")


class Formation(Base, TimestampMixin, ProvenanceMixin):
    """A formation interval (top and base) penetrated by one well."""
    __tablename__ = "formations"
    __table_args__ = (
        CheckConstraint("base_depth > top_depth", name="ck_formations_depth_order"),
        CheckConstraint(_in("depth_reference", DEPTH_REFERENCES), name="ck_formations_depth_reference"),
        UniqueConstraint("well_id", "name", "top_depth", name="uq_formation_well_name_top"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    well_id: Mapped[int] = mapped_column(ForeignKey("wells.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    top_depth: Mapped[float] = mapped_column(Float)
    base_depth: Mapped[float] = mapped_column(Float)
    depth_unit: Mapped[str] = mapped_column(String(10), default="m")
    depth_reference: Mapped[str] = mapped_column(String(10), default="MD")

    well: Mapped["Well"] = relationship(back_populates="formations")
    lithology_records: Mapped[list["LithologyRecord"]] = relationship(back_populates="formation")
    incidents: Mapped[list["Incident"]] = relationship(back_populates="formation")


class LithologyRecord(Base, TimestampMixin, ProvenanceMixin):
    __tablename__ = "lithology_records"
    __table_args__ = (
        CheckConstraint("depth_end >= depth_start", name="ck_lithology_depth_order"),
        CheckConstraint(_in("depth_reference", DEPTH_REFERENCES), name="ck_lithology_depth_reference"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    well_id: Mapped[int] = mapped_column(ForeignKey("wells.id", ondelete="CASCADE"), index=True)
    formation_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("formations.id", ondelete="SET NULL"), index=True)
    lithology_type: Mapped[str] = mapped_column(String(50), index=True)  # sandstone, shale...
    depth_start: Mapped[float] = mapped_column(Float)
    depth_end: Mapped[float] = mapped_column(Float)
    depth_unit: Mapped[str] = mapped_column(String(10), default="m")
    depth_reference: Mapped[str] = mapped_column(String(10), default="MD")
    description: Mapped[Optional[str]] = mapped_column(Text)
    source_document_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"))
    page_number: Mapped[Optional[int]] = mapped_column(Integer)

    well: Mapped["Well"] = relationship(back_populates="lithology_records")
    formation: Mapped[Optional["Formation"]] = relationship(back_populates="lithology_records")


class Incident(Base, TimestampMixin, ProvenanceMixin):
    __tablename__ = "incidents"
    __table_args__ = (
        CheckConstraint(_in("incident_type", INCIDENT_TYPES), name="ck_incidents_type"),
        CheckConstraint("depth_end IS NULL OR depth_end >= depth_start", name="ck_incidents_depth_order"),
        CheckConstraint(_in("depth_reference", DEPTH_REFERENCES), name="ck_incidents_depth_reference"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    well_id: Mapped[int] = mapped_column(ForeignKey("wells.id", ondelete="CASCADE"), index=True)
    formation_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("formations.id", ondelete="SET NULL"), index=True)
    incident_type: Mapped[str] = mapped_column(String(50), index=True)
    depth_start: Mapped[Optional[float]] = mapped_column(Float)
    depth_end: Mapped[Optional[float]] = mapped_column(Float)
    depth_unit: Mapped[str] = mapped_column(String(10), default="m")
    depth_reference: Mapped[str] = mapped_column(String(10), default="MD")
    incident_date: Mapped[Optional[date]] = mapped_column(Date)
    severity: Mapped[Optional[str]] = mapped_column(String(20))
    description: Mapped[str] = mapped_column(Text)
    source_document_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"))
    page_number: Mapped[Optional[int]] = mapped_column(Integer)

    well: Mapped["Well"] = relationship(back_populates="incidents")
    formation: Mapped[Optional["Formation"]] = relationship(back_populates="incidents")


class Document(Base, TimestampMixin, ProvenanceMixin):
    __tablename__ = "documents"
    __table_args__ = (CheckConstraint(_in("status", DOCUMENT_STATUSES), name="ck_documents_status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255), unique=True)  # safe name, no path
    file_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # SHA-256
    file_type: Mapped[str] = mapped_column(String(10))
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[Optional[int]] = mapped_column(Integer)
    doc_type: Mapped[Optional[str]] = mapped_column(String(50))  # drilling report, etc.
    report_date: Mapped[Optional[date]] = mapped_column(Date)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    extracted_metadata: Mapped[Optional[dict]] = mapped_column(JSON)
    uploaded_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="DocumentChunk.chunk_index")
    well_documents: Mapped[list["WellDocument"]] = relationship(
        back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base, TimestampMixin, ProvenanceMixin):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunk_document_index"),
        CheckConstraint(
            "depth_reference IS NULL OR " + _in("depth_reference", DEPTH_REFERENCES),
            name="ck_chunks_depth_reference",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    page_number: Mapped[Optional[int]] = mapped_column(Integer)
    section_label: Mapped[Optional[str]] = mapped_column(String(200))  # "Sheet: Formations", "Table 1"; NULL for PDFs
    content: Mapped[str] = mapped_column(Text)
    source_type: Mapped[Optional[str]] = mapped_column(String(20))  # text, table, ocr
    well_code: Mapped[Optional[str]] = mapped_column(String(50), index=True)  # as extracted
    well_id: Mapped[Optional[int]] = mapped_column(ForeignKey("wells.id", ondelete="SET NULL"))
    formation_name: Mapped[Optional[str]] = mapped_column(String(200))
    # Chunk depths are ALWAYS stored in metres (feet are converted on extraction).
    depth_start: Mapped[Optional[float]] = mapped_column(Float)
    depth_end: Mapped[Optional[float]] = mapped_column(Float)
    depth_reference: Mapped[Optional[str]] = mapped_column(String(10))  # MD / TVD, NULL if unstated
    incident_type: Mapped[Optional[str]] = mapped_column(String(50))
    vector_id: Mapped[Optional[str]] = mapped_column(String(64), unique=True)  # id in ChromaDB

    document: Mapped["Document"] = relationship(back_populates="chunks")


class WellDocument(Base):
    """Links wells and documents (many-to-many)."""
    __tablename__ = "well_documents"
    __table_args__ = (UniqueConstraint("well_id", "document_id", name="uq_well_document"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    well_id: Mapped[int] = mapped_column(ForeignKey("wells.id", ondelete="CASCADE"), index=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    well: Mapped["Well"] = relationship(back_populates="well_documents")
    document: Mapped["Document"] = relationship(back_populates="well_documents")


class QueryHistory(Base):
    __tablename__ = "query_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    question: Mapped[str] = mapped_column(Text)
    query_type: Mapped[Optional[str]] = mapped_column(String(50))
    answer: Mapped[Optional[str]] = mapped_column(Text)
    sources: Mapped[Optional[list]] = mapped_column(JSON)   # citations built from metadata
    filters: Mapped[Optional[dict]] = mapped_column(JSON)
    model_name: Mapped[Optional[str]] = mapped_column(String(100))
    latency_ms: Mapped[Optional[float]] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    title: Mapped[str] = mapped_column(String(255))
    parameters: Mapped[Optional[dict]] = mapped_column(JSON)  # radius, proposed location...
    content: Mapped[Optional[dict]] = mapped_column(JSON)
    pdf_filename: Mapped[Optional[str]] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)