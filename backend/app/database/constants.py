"""Allowed values shared by the database models, schemas and seed data."""

INCIDENT_TYPES = [
    "Lost Circulation",
    "Stuck Pipe",
    "Differential Sticking",
    "Wellbore Instability",
    "Kick",
    "Mud Loss",
    "Equipment Failure",
    "Other",
]

DEPTH_REFERENCES = ["MD", "TVD"]  # measured depth / true vertical depth
USER_ROLES = ["admin", "engineer", "viewer"]
DOCUMENT_STATUSES = ["pending", "processing", "extracted", "indexed", "failed"]

# Every synthetic record carries this provenance string.
SYNTHETIC_SOURCE = "synthetic:seed_v1"