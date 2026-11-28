"""Find well codes, formations, depths and incident types in a piece of text.

Rule: if something is not clearly present, return nothing. Never guess.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

from app.utils.unit_utils import to_metres

WELL_CODE_RE = re.compile(r"\b[A-Z]{1,4}-\d{2,4}\b")                              # NW-001
FORMATION_RE = re.compile(r"\b[A-Z][a-z]+ (?:Sandstone|Shale|Limestone|Dolomite)\b")  # Kestrel Sandstone

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"      # 1500, 1,500, 1500.5
_UNIT = r"(?:m|ft|metres|meters|feet)(?![\w/])"             # not "min" or "m/s"
_REF = r"(?:\s*(?P<ref>MD|TVD)\b)?"
RANGE_RE = re.compile(rf"(?<![\d.,])(?P<a>{_NUM})\s*(?:-|to)\s*(?P<b>{_NUM})\s*(?P<unit>{_UNIT}){_REF}")
SINGLE_RE = re.compile(rf"(?<![\d.,])(?P<v>{_NUM})\s*(?P<unit>{_UNIT}){_REF}")

# Plain keyword rules. The type "Other" is deliberately absent: we never guess "Other".
INCIDENT_PATTERNS = {
    "Differential Sticking": r"differential(?:ly)? (?:pressure )?(?:stick(?:ing)?|stuck)",
    "Stuck Pipe": r"stuck pipe|pipe (?:became |was |got )?stuck|(?:drill )?string (?:became|was|got) stuck",
    "Lost Circulation": r"lost circulation|loss(?:es)? of (?:returns|circulation)|(?:drilling )?fluid losses",
    "Mud Loss": r"mud loss(?:es)?|mud (?:was|were) lost|lost (?:drilling )?mud",
    "Wellbore Instability": r"(?:wellbore|borehole) (?:instability|collapse)|sloughing|cavings|hole enlargement|tight hole",
    "Kick": r"\bkick\b|\binflux\b",
    "Equipment Failure": r"equipment failure|pump failure|top drive failure|motor failed",
}
_INCIDENT_RES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in INCIDENT_PATTERNS.items()}


@dataclass
class DepthMention:
    metres: float
    reference: Optional[str]  # "MD", "TVD" or None when the text does not say


@dataclass
class ChunkMetadata:
    well_codes: list[str] = field(default_factory=list)
    formations: list[str] = field(default_factory=list)
    incident_types: list[str] = field(default_factory=list)
    depth_start: Optional[float] = None   # metres
    depth_end: Optional[float] = None     # metres
    depth_reference: Optional[str] = None


def _unique(items) -> list[str]:
    return list(dict.fromkeys(items))


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


def extract_well_codes(text: str) -> list[str]:
    return _unique(WELL_CODE_RE.findall(text))


def extract_depths(text: str) -> list[DepthMention]:
    mentions: list[DepthMention] = []
    for match in RANGE_RE.finditer(text):  # "1500 - 1800 m MD" gives two depths
        for key in ("a", "b"):
            mentions.append(DepthMention(to_metres(_to_float(match.group(key)), match.group("unit")), match.group("ref")))
    remaining = RANGE_RE.sub(" ", text)    # remove ranges so numbers are not counted twice
    for match in SINGLE_RE.finditer(remaining):
        mentions.append(DepthMention(to_metres(_to_float(match.group("v")), match.group("unit")), match.group("ref")))
    return mentions


def extract_incident_types(text: str) -> list[str]:
    return [name for name, pattern in _INCIDENT_RES.items() if pattern.search(text)]


def extract_chunk_metadata(text: str) -> ChunkMetadata:
    depths = extract_depths(text)
    references = {d.reference for d in depths if d.reference}
    return ChunkMetadata(
        well_codes=extract_well_codes(text),
        formations=_unique(FORMATION_RE.findall(text)),
        incident_types=extract_incident_types(text),
        depth_start=min((d.metres for d in depths), default=None),
        depth_end=max((d.metres for d in depths), default=None),
        depth_reference=references.pop() if len(references) == 1 else None,  # conflicting refs: unknown
    )