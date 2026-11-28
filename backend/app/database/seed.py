"""Generate clearly labeled SYNTHETIC wells for development and testing.

Everything here is invented: well names, coordinates, formation names,
lithology descriptions and incidents. The links between lithology and incident
type are demo assumptions, NOT geological findings. A fixed random seed keeps
the output identical on every run.
"""
import random
from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.constants import SYNTHETIC_SOURCE
from app.database.models import Formation, Incident, LithologyRecord, Well

FIELD_NAME = "Synthetic Demo Field (fictional)"
TOTAL_WELLS = 12
WELLS_PER_CLUSTER = 4
# Three fictional clusters; wells inside a cluster are only a few km apart,
# which gives the nearby-well search (Stage 7) something meaningful to find.
CLUSTER_CENTRES = [(25.000, 71.000), (25.150, 71.200), (24.850, 71.100)]
STATUSES = ["Completed", "Plugged and Abandoned", "Suspended"]
SEVERITIES = ["Low", "Medium", "High"]

# (formation name, lithology, typical thickness in metres)
STRATIGRAPHY = [
    ("Kestrel Sandstone", "sandstone", 450),
    ("Marlow Shale", "shale", 380),
    ("Ridgeback Limestone", "limestone", 320),
    ("Harbor Sandstone", "sandstone", 500),
    ("Vantage Shale", "shale", 400),
    ("Orrin Dolomite", "dolomite", 350),
]

LITHOLOGY_DESCRIPTIONS = {
    "sandstone": [
        "Light grey, fine to medium grained, moderately sorted sandstone with good visual porosity.",
        "Brownish, medium grained, friable sandstone with minor shale laminations.",
        "White to light grey, well cemented, fine grained sandstone with tight porosity.",
    ],
    "shale": [
        "Dark grey, fissile shale, firm to moderately hard, with occasional silty laminations.",
        "Grey to dark grey, blocky shale, slightly calcareous, trace pyrite.",
        "Medium grey, soft to firm, sticky shale with minor silt stringers.",
    ],
    "limestone": [
        "Cream to light grey, fractured limestone with occasional vuggy porosity.",
        "Off-white, microcrystalline, dense limestone with scattered stylolites.",
        "Light brown, bioclastic limestone with moderate secondary porosity.",
    ],
    "dolomite": [
        "Tan to light brown, crystalline dolomite with intercrystalline porosity.",
        "Grey-brown, dense dolomite with thin anhydrite streaks.",
        "Light grey, sucrosic dolomite with minor vugs.",
    ],
}

# Demo assumption only: which incident types are plausible per lithology.
LITHOLOGY_INCIDENTS = {
    "sandstone": ["Lost Circulation", "Differential Sticking", "Kick", "Equipment Failure"],
    "shale": ["Wellbore Instability", "Stuck Pipe", "Equipment Failure"],
    "limestone": ["Lost Circulation", "Mud Loss", "Kick"],
    "dolomite": ["Mud Loss", "Lost Circulation", "Other"],
}

# Incidents that affect an interval (they get a depth_end), not a single depth.
INTERVAL_INCIDENTS = {"Lost Circulation", "Mud Loss", "Differential Sticking", "Wellbore Instability"}

INCIDENT_TEMPLATES = {
    "Lost Circulation": [
        "Partial lost circulation occurred at {depth} m MD in the {formation}. Fluid returns decreased and lost circulation material was added to the mud system.",
        "Total loss of returns was recorded at {depth} m MD while drilling the {formation}; a lost circulation pill was spotted before drilling resumed.",
        "Drilling fluid losses to the formation were observed at {depth} m MD in the {formation}, with the pit volume dropping steadily.",
    ],
    "Stuck Pipe": [
        "The drill string became stuck at {depth} m MD in the {formation} during a connection. Jarring operations freed the pipe after several hours.",
        "Stuck pipe was reported at {depth} m MD in the {formation} while tripping out; the string was worked free with torque and overpull.",
        "Pipe stuck at {depth} m MD in the {formation} after a pack-off around the bottomhole assembly; the string was eventually freed.",
    ],
    "Differential Sticking": [
        "Differential sticking occurred at {depth} m MD in the {formation} after the pipe remained static across a permeable zone.",
        "The drill string was differentially stuck at {depth} m MD in the {formation}; a spotting fluid was used to free the pipe.",
        "Differential pressure sticking was reported opposite the permeable {formation} at {depth} m MD during a survey.",
    ],
    "Wellbore Instability": [
        "Wellbore instability with hole enlargement and cavings was observed at {depth} m MD in the {formation}.",
        "Sloughing shale and tight hole conditions were reported at {depth} m MD in the {formation}, causing repeated reaming.",
        "Borehole collapse indications, including large cavings at the shakers, occurred at {depth} m MD in the {formation}.",
    ],
    "Kick": [
        "A kick was detected at {depth} m MD in the {formation}, shown by a pit gain and increased flow; the well was shut in and the influx circulated out.",
        "Well control event: gas influx at {depth} m MD in the {formation} produced a pit gain, and the well was shut in and killed.",
        "An influx of formation fluid entered the wellbore at {depth} m MD in the {formation}; the blowout preventer was closed and the kick was circulated out.",
    ],
    "Mud Loss": [
        "Mud losses were recorded at {depth} m MD in the {formation}, with seepage losses increasing in a fractured interval.",
        "Progressive mud loss occurred at {depth} m MD in the {formation} while drilling through a vuggy zone.",
        "Significant volumes of drilling mud were lost into the {formation} at {depth} m MD.",
    ],
    "Equipment Failure": [
        "Mud pump failure at {depth} m MD in the {formation} caused a delay while the pump was repaired.",
        "A top drive failure occurred at {depth} m MD while drilling the {formation}, delaying operations.",
        "The downhole motor failed at {depth} m MD in the {formation} and the bottomhole assembly was pulled to surface for replacement.",
    ],
    "Other": [
        "An unplanned operational delay occurred at {depth} m MD in the {formation} due to severe weather at the rig site.",
        "Drilling was paused at {depth} m MD in the {formation} to resolve a supply delay.",
        "A planned wiper trip at {depth} m MD in the {formation} was extended after a survey tool malfunction.",
    ],
}


def _make_well(rng: random.Random, number: int) -> Well:
    """Build one synthetic well with its formations, lithology and incidents."""
    lat0, lon0 = CLUSTER_CENTRES[(number - 1) // WELLS_PER_CLUSTER]
    spud = date(2008, 1, 1) + timedelta(days=rng.randint(0, 5000))
    scale = rng.uniform(0.85, 1.15)
    n_units = rng.choice([4, 5, 6, 6])  # some wells are shallower than others

    # Compute formation depths: each formation starts where the previous ended.
    intervals = []
    top = 0.0
    for name, lithology, base_thickness in STRATIGRAPHY[:n_units]:
        thickness = float(round(base_thickness * scale * rng.uniform(0.9, 1.1)))
        intervals.append((name, lithology, top, top + thickness))
        top += thickness

    well = Well(
        well_code=f"NW-{number:03d}",
        name=f"Synthetic Well {number:03d}",
        field_name=FIELD_NAME,
        latitude=round(lat0 + rng.uniform(-0.03, 0.03), 5),
        longitude=round(lon0 + rng.uniform(-0.03, 0.03), 5),
        coordinate_crs="WGS84",
        total_depth=top,
        depth_unit="m",
        depth_reference="MD",
        status=rng.choice(STATUSES),
        spud_date=spud,
        data_source=SYNTHETIC_SOURCE,
        is_synthetic=True,
    )

    formation_objects = []
    for name, lithology, top_d, base_d in intervals:
        formation = Formation(
            well=well, name=name, top_depth=top_d, base_depth=base_d,
            data_source=SYNTHETIC_SOURCE, is_synthetic=True,
        )
        LithologyRecord(
            well=well, formation=formation, lithology_type=lithology,
            depth_start=top_d, depth_end=base_d,
            description=rng.choice(LITHOLOGY_DESCRIPTIONS[lithology]),
            data_source=SYNTHETIC_SOURCE, is_synthetic=True,
        )
        formation_objects.append((formation, lithology))

    for _ in range(rng.randint(1, 3)):
        formation, lithology = rng.choice(formation_objects)
        incident_type = rng.choice(LITHOLOGY_INCIDENTS[lithology])
        depth = float(round(rng.uniform(formation.top_depth + 10, formation.base_depth - 10)))
        depth_end = None
        if incident_type in INTERVAL_INCIDENTS:
            depth_end = min(depth + rng.randint(5, 40), formation.base_depth)
        Incident(
            well=well, formation=formation, incident_type=incident_type,
            depth_start=depth, depth_end=depth_end,
            incident_date=spud + timedelta(days=rng.randint(10, 120)),
            severity=rng.choice(SEVERITIES),
            description=rng.choice(INCIDENT_TEMPLATES[incident_type]).format(
                depth=int(depth), formation=formation.name),
            data_source=SYNTHETIC_SOURCE, is_synthetic=True,
        )
    return well


def _count(db: Session, model) -> int:
    return db.scalar(select(func.count()).select_from(model))


def seed_synthetic_data(db: Session) -> dict:
    """Insert synthetic data. Safe to run twice: it skips if already seeded."""
    existing = db.scalar(
        select(func.count()).select_from(Well).where(Well.data_source == SYNTHETIC_SOURCE))
    if existing:
        return {"skipped": True, "reason": f"{existing} synthetic wells already exist"}

    rng = random.Random(42)
    for number in range(1, TOTAL_WELLS + 1):
        db.add(_make_well(rng, number))
    db.commit()

    return {
        "skipped": False,
        "wells": _count(db, Well),
        "formations": _count(db, Formation),
        "lithology_records": _count(db, LithologyRecord),
        "incidents": _count(db, Incident),
    }


def remove_synthetic_data(db: Session) -> int:
    """Delete all synthetic wells (children are removed by cascade)."""
    wells = db.scalars(select(Well).where(Well.is_synthetic.is_(True))).all()
    for well in wells:
        db.delete(well)
    db.commit()
    return len(wells)