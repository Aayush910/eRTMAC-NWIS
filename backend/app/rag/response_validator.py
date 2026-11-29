"""Simple automated checks on an LLM answer.

These checks catch some problems. They do NOT prove that an answer is correct.
"""
import re
from dataclasses import dataclass, field

from app.ingestion.metadata_extractor import extract_depths, extract_well_codes
from app.rag.citations import CITATION_RE
from app.rag.prompt_templates import INSUFFICIENT_TOKEN

DEPTH_TOLERANCE_M = 0.5


@dataclass
class ValidationResult:
    answer: str
    cited: list[int]
    warnings: list[str] = field(default_factory=list)


def is_refusal(text: str) -> bool:
    """True when the model's reply is essentially just INSUFFICIENT_EVIDENCE (citation markers and
    punctuation around it do not matter, for example "[1] [2] INSUFFICIENT_EVIDENCE")."""
    upper = text.upper()
    if INSUFFICIENT_TOKEN not in upper:
        return False
    remainder = re.sub(r"\[\d+\]|[^A-Z]", "", upper.replace(INSUFFICIENT_TOKEN, ""))
    return len(remainder) < 15


def strip_refusal_token(text: str) -> str:
    return re.sub(INSUFFICIENT_TOKEN, "", text, flags=re.IGNORECASE).strip()


def validate_answer(answer: str, source_count: int, evidence_text: str) -> ValidationResult:
    warnings: list[str] = []
    valid_numbers = set(range(1, source_count + 1))
    found = [int(n) for n in CITATION_RE.findall(answer)]

    # 1. Citation markers must point to evidence that exists.
    invalid = sorted({n for n in found if n not in valid_numbers})
    if invalid:
        answer = CITATION_RE.sub(lambda m: m.group(0) if int(m.group(1)) in valid_numbers else "", answer)
        warnings.append(f"Removed citation marker(s) that do not match any evidence passage: {invalid}.")
    cited = sorted({n for n in found if n in valid_numbers})
    if not cited:
        warnings.append("The answer contains no citation markers, so none of its statements are linked "
                        "to a source. Treat it as unverified.")

    # 2. Well codes in the answer must appear in the evidence.
    unknown_wells = sorted(set(extract_well_codes(answer)) - set(extract_well_codes(evidence_text)))
    if unknown_wells:
        warnings.append(f"The answer mentions well code(s) that do not appear in the retrieved evidence: {unknown_wells}.")

    # 3. Depth values (with units) in the answer must appear in the evidence.
    evidence_depths = [d.metres for d in extract_depths(evidence_text)]
    unsupported = sorted({
        d.metres for d in extract_depths(answer)
        if not any(abs(d.metres - e) <= DEPTH_TOLERANCE_M for e in evidence_depths)
    })
    if unsupported:
        warnings.append(f"The answer states depth value(s), in metres, that were not found in the retrieved evidence: {unsupported}.")

    return ValidationResult(answer=answer.strip(), cited=cited, warnings=warnings)