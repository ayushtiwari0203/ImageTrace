"""Structured JSON and PDF investigation report builder."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from imagetrace.engines.pipeline import OBSERVATIONS_NOTICE, UnifiedAnalysisResult


def build_json_report(analysis: UnifiedAnalysisResult, include_gps: bool = False) -> dict[str, Any]:
    """Build an export-ready report separating direct observations from model estimates."""
    modules_copy = copy.deepcopy({k: v.model_dump() for k, v in analysis.modules.items()})
    if not include_gps and "metadata" in modules_copy:
        findings = modules_copy["metadata"].get("findings", {})
        if findings.get("gps_present"):
            findings["gps_latitude"] = None
            findings["gps_longitude"] = None
            findings["gps_altitude_m"] = None
            findings.setdefault("warnings", []).append("GPS coordinates omitted from exported report by default.")

    return {
        "report_schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_id": analysis.analysis_id,
        "image_id": analysis.image_id,
        "overall_status": analysis.overall_status,
        "total_duration_ms": analysis.total_duration_ms,
        "scientific_notice": OBSERVATIONS_NOTICE,
        "direct_file_observations": {
            "input_image": analysis.input_image,
            "metadata": modules_copy.get("metadata"),
        },
        "model_predictions": {
            "classification": modules_copy.get("classification"),
            "localization": modules_copy.get("localization"),
        },
        "similarity_candidates": modules_copy.get("retrieval"),
        "ai_generated_estimates": modules_copy.get("restoration"),
    }


def build_pdf_report(
    analysis: UnifiedAnalysisResult,
    output_path: Path,
    include_gps: bool = False,
) -> Path:
    """Render a clean PDF investigation report with ReportLab."""
    report_data = build_json_report(analysis, include_gps=include_gps)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(dest), pagesize=A4, title=f"ImageTrace AI Report - {analysis.analysis_id}")
    styles = getSampleStyleSheet()
    story: list[Any] = [
        Paragraph("ImageTrace AI — Technical Image Investigation Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"<b>Analysis ID:</b> {analysis.analysis_id}", styles["Normal"]),
        Paragraph(f"<b>Image ID:</b> {analysis.image_id}", styles["Normal"]),
        Paragraph(f"<b>Generated (UTC):</b> {report_data['generated_at_utc']}", styles["Normal"]),
        Paragraph(f"<b>Overall Status:</b> {analysis.overall_status}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph(f"<i>{OBSERVATIONS_NOTICE}</i>", styles["BodyText"]),
        Spacer(1, 12),
    ]

    inp = analysis.input_image
    story.append(Paragraph("1. Direct File Observations", styles["Heading2"]))
    obs_rows = [
        ["Property", "Value"],
        ["Filename", str(inp.get("original_filename", "unavailable"))],
        ["Format", str(inp.get("detected_format", "unavailable"))],
        ["Dimensions", f"{inp.get('width', '?')} x {inp.get('height', '?')}"],
        ["File Size (bytes)", str(inp.get("file_size_bytes", "unavailable"))],
        ["SHA-256", str(inp.get("sha256", "unavailable"))],
    ]
    tbl = Table(obs_rows, colWidths=[140, 340])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ]
        )
    )
    story.extend([tbl, Spacer(1, 12)])

    story.append(Paragraph("2. Analysis Module Outcomes", styles["Heading2"]))
    for mod_name, outcome in analysis.modules.items():
        story.append(
            Paragraph(
                f"<b>{mod_name.upper()}</b> — status: {outcome.status} | model: {outcome.model_version} "
                f"| duration: {outcome.duration_ms:.1f} ms",
                styles["Heading3"],
            )
        )
        if outcome.confidence is not None:
            story.append(Paragraph(f"Confidence / Score: {outcome.confidence:.4f}", styles["Normal"]))
        for warn in outcome.warnings:
            story.append(Paragraph(f"Note: {warn}", styles["BodyText"]))
        story.append(Spacer(1, 6))

    doc.build(story)
    return dest
