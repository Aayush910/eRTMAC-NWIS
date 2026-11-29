"""Petroleum-engineering domain knowledge used by the search system."""
import re

# Parameters an engineer may ask for. name -> wording that counts as evidence for it.
# A question that asks for a parameter that no retrieved passage mentions cannot be answered from the documents.
PARAMETER_TERMS: dict[str, tuple[str, ...]] = {
    "mud weight": ("mud weight", "mud density", "drilling fluid density", "mud wt"),
    "formation pressure": ("formation pressure", "pore pressure", "reservoir pressure"),
    "fracture gradient": ("fracture gradient", "fracture pressure"),
    "rate of penetration": ("rate of penetration", "rop", "penetration rate"),
    "weight on bit": ("weight on bit", "wob"),
    "torque": ("torque",),
    "flow rate": ("flow rate", "pump rate", "circulation rate"),
    "casing size": ("casing size", "casing diameter", "casing program", "casing shoe"),
    "cement": ("cement", "cementing"),
    "temperature": ("temperature", "bht"),
    "viscosity": ("viscosity", "yield point"),
    "cost": ("cost", "afe", "budget", "expenditure"),
    "non-productive time": ("non-productive time", "npt"),
    "gamma ray": ("gamma ray", "gamma-ray"),
    "resistivity": ("resistivity",),
}


def _contains(text: str, term: str) -> bool:
    """Whole-word match, so "rop" does not match "drop"."""
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def requested_parameters(question: str) -> list[str]:
    lowered = question.lower()
    return [name for name, terms in PARAMETER_TERMS.items() if any(_contains(lowered, t) for t in terms)]


def parameters_supported(names: list[str], texts: list[str]) -> tuple[list[str], list[str]]:
    """Which of the requested parameters are mentioned in the evidence? Returns (present, missing)."""
    lowered = [t.lower() for t in texts]
    present = [n for n in names if any(_contains(t, term) for t in lowered for term in PARAMETER_TERMS[n])]
    return present, [n for n in names if n not in present]