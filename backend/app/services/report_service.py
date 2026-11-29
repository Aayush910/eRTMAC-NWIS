"""PDF reports (ReportLab). Works on plain dictionaries, so it does not depend on the database models.

Every report carries a decision-support disclaimer and a clear warning when the data is synthetic.
"""
from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DISCLAIMER = ("Decision-support output generated from the indexed documents and records. It must be checked against "
              "the source documents by a qualified engineer before any operational use.")
SYNTHETIC_WARNING = "This report contains SYNTHETIC (fictional) data. It does not describe real wells."
_MARGIN = 18 * mm
_REPLACEMENTS = {"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                 "\u2265": ">=", "\u2264": "<=", "\u2022": "-", "\u00a0": " "}


def clean(value) -> str:
    """Text that is safe for ReportLab: the standard PDF fonts only cover Latin-1."""
    text = "" if value is None else str(value)
    for old, new in _REPLACEMENTS.items():
        text = text.replace(old, new)
    return escape(text.encode("latin-1", "replace").decode("latin-1"))


def num(value, digits: int = 1, unit: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}{unit}" if isinstance(value, (int, float)) else str(value)


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=18, spaceAfter=4),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=9, textColor=colors.grey, spaceAfter=8),
        "h": ParagraphStyle("h", parent=base["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4),
        "p": ParagraphStyle("p", parent=base["Normal"], fontSize=9.5, leading=13, spaceAfter=3),
        "cell": ParagraphStyle("c", parent=base["Normal"], fontSize=8, leading=10),
        "warn": ParagraphStyle("w", parent=base["Normal"], fontSize=9, textColor=colors.HexColor("#8a1c1c"),
                               backColor=colors.HexColor("#fdeaea"), borderPadding=4, spaceAfter=8),
    }


def _table(spec: dict, styles) -> Table:
    available = A4[0] - 2 * _MARGIN
    widths = spec.get("widths") or [1] * len(spec["header"])
    widths = [available * w / sum(widths) for w in widths]
    head = ParagraphStyle("hc", parent=styles["cell"], textColor=colors.white, fontName="Helvetica-Bold")
    data = [[Paragraph(clean(c), head) for c in spec["header"]]]
    data += [[Paragraph(clean(c), styles["cell"]) for c in row] for row in spec["rows"]]
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4858")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f8")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return table


def build_pdf(title: str, subtitle: str, sections: list, synthetic: bool = False) -> bytes:
    """sections: [{"heading": str, "text": [str, ...], "table": {"header": [...], "rows": [[...]], "widths": [...]}}]"""
    styles = _styles()
    story = [Paragraph(clean(title), styles["title"]), Paragraph(clean(subtitle), styles["sub"])]
    if synthetic:
        story.append(Paragraph(clean(SYNTHETIC_WARNING), styles["warn"]))
    for section in sections:
        if section.get("heading"):
            story.append(Paragraph(clean(section["heading"]), styles["h"]))
        for line in section.get("text", []):
            story.append(Paragraph(clean(line), styles["p"]))
        table = section.get("table")
        if table:
            if table["rows"]:
                story.append(_table(table, styles))
            else:
                story.append(Paragraph("None recorded.", styles["p"]))
        story.append(Spacer(1, 3))
    story += [Spacer(1, 8), Paragraph(clean(DISCLAIMER), styles["sub"])]

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(_MARGIN, 10 * mm, f"eRTMAC-NWIS | generated {stamp}")
        canvas.drawRightString(A4[0] - _MARGIN, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=_MARGIN, rightMargin=_MARGIN,
                            topMargin=_MARGIN, bottomMargin=18 * mm, title=clean(title), author="eRTMAC-NWIS")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def _depth(start, end) -> str:
    if start is None:
        return "-"
    return num(start, 0) if end is None or end == start else f"{num(start, 0)}-{num(end, 0)}"


def build_well_report(w: dict) -> bytes:
    unit = w.get("depth_unit") or "m"
    details = [
        ["Well code", w.get("well_code")], ["Name", w.get("name")], ["Field", w.get("field_name") or "-"],
        ["Location", f"{num(w.get('latitude'), 5)}, {num(w.get('longitude'), 5)} ({w.get('coordinate_crs') or '-'})"],
        ["Total depth", f"{num(w.get('total_depth'), 0)} {unit} {w.get('depth_reference') or ''}"],
        ["Status", w.get("status") or "-"], ["Spud date", w.get("spud_date") or "-"],
        ["Data source", w.get("data_source") or "-"],
    ]
    incidents = w.get("incidents", [])
    sections = [
        {"heading": "Well details", "table": {"header": ["Item", "Value"], "rows": details, "widths": [1, 3]}},
        {"heading": f"Formations ({len(w.get('formations', []))})", "table": {
            "header": ["Formation", f"Top ({unit})", f"Base ({unit})"],
            "rows": [[f["name"], num(f.get("top_depth"), 0), num(f.get("base_depth"), 0)] for f in w.get("formations", [])],
            "widths": [3, 1, 1]}},
        {"heading": f"Lithology records ({len(w.get('lithology', []))})", "table": {
            "header": ["Lithology", f"From ({unit})", f"To ({unit})"],
            "rows": [[r["lithology_type"], num(r.get("depth_start"), 0), num(r.get("depth_end"), 0)]
                     for r in w.get("lithology", [])],
            "widths": [3, 1, 1]}},
        {"heading": f"Recorded incidents ({len(incidents)})",
         "text": ["Incident records come from the structured database. Incidents found only inside documents "
                  "are searchable with the assistant but are not listed here."],
         "table": {"header": ["Type", f"Depth ({unit})", "Severity", "Description"],
                   "rows": [[i["incident_type"], _depth(i.get("depth_start"), i.get("depth_end")),
                             i.get("severity") or "-", i.get("description") or ""] for i in incidents],
                   "widths": [2, 1.3, 1, 5]}},
    ]
    return build_pdf(f"Well report: {w.get('well_code')}", w.get("name") or "", sections,
                     synthetic=bool(w.get("is_synthetic")))


def build_nearby_report(r: dict) -> bytes:
    s = r["summary"]
    sections = [
        {"heading": "Search", "text": [
            f"Centre: {num(r['center']['latitude'], 5)}, {num(r['center']['longitude'], 5)}. "
            f"Radius: {r['radius_km']:g} km. Wells found: {r['total_found']}.",
            f"Nearest: {num(s.get('nearest_km'), 2, ' km')}. Farthest: {num(s.get('farthest_km'), 2, ' km')}. "
            f"Incidents recorded for these wells: {s.get('total_incidents', 0)}."]},
        {"heading": "Offset wells (nearest first)", "table": {
            "header": ["Well", "km", "Dir", "TD", "Status", "Incidents", "Formations"],
            "rows": [[x["well_code"], num(x["distance_km"], 2), x["direction"], num(x.get("total_depth"), 0),
                      x.get("status") or "-", f"{x['incident_count']} ({', '.join(x['incident_types']) or '-'})",
                      ", ".join(x.get("formations", []))] for x in r["wells"]],
            "widths": [1.2, 0.9, 0.7, 0.9, 1.5, 2.2, 3]}},
        {"heading": "Notes", "text": r.get("notes", [])},
    ]
    return build_pdf("Offset well report", "Registered wells within the search radius", sections,
                     synthetic=bool(r.get("contains_synthetic_data")))


def build_query_report(q: dict) -> bytes:
    sources = q.get("sources") or []
    answer_lines = [line for line in (q.get("answer") or "").splitlines() if line.strip()] or ["(no answer)"]
    sections = [
        {"heading": "Question", "text": [q.get("question") or ""]},
        {"heading": "Answer", "text": answer_lines},
        {"heading": f"Sources ({len(sources)})", "table": {
            "header": ["#", "Document", "Page", "Well", "Evidence"],
            "rows": [[s.get("number"), s.get("document_name"), s.get("page_number") or "-",
                      s.get("well_code") or "-", s.get("snippet") or ""] for s in sources],
            "widths": [0.4, 2, 0.6, 1, 6]}},
        {"heading": "Run details", "text": [
            f"Model: {q.get('model_name') or 'none (no LLM call)'}. Latency: {num(q.get('latency_ms'), 0, ' ms')}. "
            f"Query id: {q.get('id')}. Time: {q.get('created_at') or '-'}."]},
    ]
    return build_pdf(f"Query report #{q.get('id')}", "Answer with its evidence", sections,
                     synthetic=any(s.get("is_synthetic") for s in sources))
